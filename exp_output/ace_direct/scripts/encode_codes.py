"""Stage 2 (ComfyUI venv, CPU only): clip -> ACE-Step 1.5 VAE latent (25 Hz, 64-d) -> FSQ codes (5 Hz) -> hints.

Loads only the VAE encoder/decoder and the tokenizer/detokenizer weights from the AIO checkpoint
(no DiT, no LM), builds them with ComfyUI's own classes (comfy/ldm/ace/ace_step15.py, comfy/ldm/audio/autoencoder.py),
and writes audio/codes/<clip>.npz with:
  lat_mean [T,64] (VAE posterior mean), lat_samp [T,64] (one posterior sample, as ComfyUI's VAEEncode does),
  idx_mean / idx_samp [T/5] FSQ indices (0..63999), q6_mean [T/5,6] quantized digits in [-1,1],
  hints_mean [T,64] detokenizer output (what the DiT sees as the cover source), pre6_mean [T/5,6] pre-quant values.
Padding to a multiple of 5 frames uses the silence latent, as upstream and our cover node do.

Run: CUDA_VISIBLE_DEVICES="" nice -n 15 ~/w/ComfyUI/.venv/bin/python -I exp_output/ace_direct/scripts/encode_codes.py [clip ...]
Optional: --decode-hints <clip> also VAE-decodes the hints and the mean latent of that clip to wav (what codes alone carry).
"""
import os
import sys
import time
import pathlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
COMFY = pathlib.Path("/home/newub/w/ComfyUI")
sys.path.insert(0, str(COMFY))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

_argv = sys.argv
sys.argv = [_argv[0], "--cpu"]  # comfy.cli_args parses sys.argv once, at import
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.ops  # noqa: E402
import comfy.ldm.ace.ace_step15 as ace15  # noqa: E402
from comfy.ldm.audio.autoencoder import AudioOobleckVAE  # noqa: E402
sys.argv = _argv

CKPT = COMFY / "models/checkpoints/ace_step_1.5_turbo_aio.safetensors"
HERE = pathlib.Path(__file__).resolve().parents[1]
CLIPS = HERE / "audio" / "clips"
OUT = HERE / "audio" / "codes"
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def sub_sd(prefix):
    sd = {}
    with safe_open(str(CKPT), "pt") as f:
        for k in f.keys():
            if k.startswith(prefix):
                sd[k[len(prefix):]] = f.get_tensor(k).float()
    return sd


def build():
    ops = comfy.ops.disable_weight_init
    vae = AudioOobleckVAE(strides=[2, 4, 4, 6, 10])
    missing, unexpected = vae.load_state_dict(sub_sd("vae."), strict=False)
    assert not unexpected and not [m for m in missing if "bottleneck" not in m], (missing[:5], unexpected[:5])
    tok = ace15.AceStepAudioTokenizer(64, 2048, 5, fsq_dim=2048, fsq_levels=[8, 8, 8, 5, 5, 5],
                                      fsq_input_num_quantizers=1, num_layers=2, head_dim=128, rms_norm_eps=1e-6,
                                      dtype=torch.float32, operations=ops)
    tok.load_state_dict(sub_sd("model.diffusion_model.tokenizer."), strict=True)
    detok = ace15.AudioTokenDetokenizer(2048, 5, 64, num_layers=2, head_dim=128, dtype=torch.float32, operations=ops)
    detok.load_state_dict(sub_sd("model.diffusion_model.detokenizer."), strict=True)
    for m in (vae, tok, detok):
        m.eval()
    return vae, tok, detok


@torch.no_grad()
def codes_of(tok, detok, lat):
    """lat [T,64] -> (indices [T5], q6 [T5,6], pre6 [T5,6], hints [T,64])."""
    t = lat.shape[0]
    n = -(-t // 5) * 5
    sil = ace15.get_silence_latent(n, "cpu")[0].movedim(0, -1)  # [n,64]
    x = torch.cat([lat, sil[t:n]], 0)[None]
    x5 = x.view(1, n // 5, 5, 64)
    h = tok.attention_pooler(tok.audio_acoustic_proj(x5))
    rq = tok.quantizer
    z = rq.project_in(h)
    sc = rq.soft_clamp_input_value
    z = (z / sc).tanh() * sc
    fsq = rq.layers[0]
    zz = fsq.project_in(z)
    q6 = fsq.bound(zz)
    idx = fsq.codes_to_indices(q6)  # float32 here, exact
    quantized, idx2 = rq(h)
    assert torch.equal(idx[..., None].int(), idx2.int()), "index mismatch vs ResidualFSQ.forward"
    hints = detok(quantized)[0, :t]
    return idx[0].numpy(), q6[0].numpy(), zz[0].tanh().numpy(), hints.numpy()


@torch.no_grad()
def main():
    args = sys.argv[1:]
    dec = None
    if "--decode-hints" in args:
        i = args.index("--decode-hints")
        dec = args[i + 1]
        del args[i:i + 2]
    names = args or sorted(p.stem for p in CLIPS.glob("*.npy"))
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vae, tok, detok = build()
    print(f"built in {time.time() - t0:.1f}s", flush=True)
    for name in names:
        dst = OUT / f"{name}.npz"
        if dst.exists() and name != dec:
            continue
        t0 = time.time()
        y = torch.from_numpy(np.load(CLIPS / f"{name}.npy"))[None]
        crop = float(os.environ.get("ACE_DIRECT_CROP_S", "0"))  # codes are local (5-frame windows), so a crop is safe
        if crop > 0:
            y = y[..., : int(crop * 48000)]
        enc = vae.encoder(y)
        mean, scale = enc.chunk(2, dim=1)
        std = torch.nn.functional.softplus(scale) + 1e-4
        g = torch.Generator().manual_seed(0)
        samp = mean + std * torch.randn(mean.shape, generator=g)
        lat_m, lat_s = mean[0].T.contiguous(), samp[0].T.contiguous()
        im, qm, pm, hm = codes_of(tok, detok, lat_m)
        is_, _, _, _ = codes_of(tok, detok, lat_s)
        np.savez_compressed(dst, lat_mean=lat_m.numpy(), lat_samp=lat_s.numpy(), idx_mean=im, idx_samp=is_,
                            q6_mean=qm, pre6_mean=pm, hints_mean=hm, std_mean=float(std.mean()))
        print(f"{name}: T={lat_m.shape[0]} codes={len(im)} std={float(std.mean()):.4f} "
              f"samp==mean {np.mean(im == is_):.3f} ({time.time() - t0:.1f}s)", flush=True)
        if name == dec:  # saved as .npy; scripts/npy_to_flac.py (.venv-music) writes listenable files
            for tag, lat in (("hints", torch.from_numpy(hm)), ("latent", lat_m)):
                wav = vae.decode(lat.T[None])[0].clamp(-1, 1).numpy()
                np.save(HERE / "audio" / f"decoded_{name}_{tag}.npy", wav)
                print("decoded", tag, wav.shape, flush=True)


if __name__ == "__main__":
    main()
