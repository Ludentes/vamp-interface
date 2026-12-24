"""The audio encoder and decoder with real tensors around «флешки», for the number guide.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_vae.py TRACE.pt TAKE.json OUT.pt"""
import json, os, subprocess, sys
from pathlib import Path
tr, take, out = (Path(p).resolve() for p in sys.argv[1:4]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C, C + "/custom_nodes"]; sys.argv = sys.argv[:1]
import numpy as np, torch, nodes                                               # noqa: E402
import comfy.model_management as mm                                            # noqa: E402
I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}; T = torch.load(tr, weights_only=False); o = {}
with torch.no_grad():
    _, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"]); ae = vae.first_stage_model
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{C}/input/{I['10']['audio']}", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    y = torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy())[None]; cut = y.shape[-1] % 1920 // 2; y = y[..., cut:]; o["guide_audio"], o["cut"] = y[0], cut      # ComfyUI drops half of the odd rest at the start
    mm.load_model_gpu(vae.patcher); x = y[..., :y.shape[-1] // 1920 * 1920].to("cuda", torch.float32); ae.float()
    x = vae.process_input(x); enc = ae.encoder; dec = ae.decoder; o["enc_shapes"], o["dec_shapes"] = [], []
    hs = [l.register_forward_hook(lambda m, i, r, n=type(l).__name__: o["enc_shapes"].append((n, tuple(i[0].shape), tuple(r.shape)))) for l in enc.layers]
    hs += [l.register_forward_hook(lambda m, i, r, n=type(l).__name__: o["dec_shapes"].append((n, tuple(i[0].shape), tuple(r.shape)))) for l in dec.layers]
    h = enc(x); mean, scale = h.chunk(2, 1); std = torch.nn.functional.softplus(scale) + 1e-4; o.update(mean=mean[0].cpu(), std=std[0].cpu())
    z = mean; rec = dec(z); o["rec_guide"] = rec[0].cpu(); fin = T["final_latent"].to("cuda"); song = dec(fin); o["song"] = song[0].cpu()
    [q.remove() for q in hs]; o["enc_shapes"], o["dec_shapes"] = o["enc_shapes"], o["dec_shapes"][:len(dec.layers)]
    # one real convolution, small enough to redo by hand: the first layer, one output channel, at the word
    c1 = enc.layers[0]; o["conv1_w"] = c1.weight.detach().cpu(); o["conv1_b"] = c1.bias.detach().cpu(); o["conv1_out"] = c1(x[..., 207360 - 64:207360 + 64])[0].cpu()
    # snake numbers of the first residual unit
    sn = enc.layers[1].layers[0].layers[0]; o["snake_alpha"], o["snake_beta"] = sn.alpha.detach().exp().cpu(), sn.beta.detach().exp().cpu()
    # how far does one latent frame reach? change frame 108 only and listen where the audio changes
    z2 = fin.clone(); z2[:, :, 108] = 0; d = (dec(z2) - song).abs().amax(1)[0].cpu(); o["frame108_effect"] = d
    # one channel at a time: what each of the 64 channels does to the word
    eff = []
    a, b = 95, 140; base = dec(fin[:, :, a:b])
    for ch in range(64): z3 = fin[:, :, a:b].clone(); z3[:, ch] = 0; eff.append(float((dec(z3) - base).pow(2).mean().sqrt()))
    o["channel_effect"] = eff
    o["params"] = (sum(p.numel() for p in enc.parameters()), sum(p.numel() for p in dec.parameters()))
    # is the sum of latents the latent of the sum?  a random latent and a noised latent through the decoder
    o["noise_song_rms"] = float(dec(torch.randn_like(fin[:, :, :200])).pow(2).mean().sqrt()); o["process_out"] = str(getattr(vae, "process_output", None))
torch.save(o, out); print(o["enc_shapes"]); print(o["dec_shapes"]); print("params", o["params"], "std median", float(o["std"].median()), "max", float(o["std"].max()), "mean rms", float(o["mean"].std()))
g = o["guide_audio"][:, :o["rec_guide"].shape[-1]]; r = o["rec_guide"]; print("reconstruction SNR dB", float(10 * torch.log10(g.pow(2).mean() / (g - r).pow(2).mean())), "corr", float(torch.corrcoef(torch.stack([g.flatten(), r.flatten()]))[0, 1]))
d = o["frame108_effect"]; w = torch.nonzero(d > 1e-3 * d.max()).flatten(); print("frame 108 reaches", (float(w.min()) / 48000, float(w.max()) / 48000), "peak at", float(d.argmax()) / 48000, "frame is", 108 / 25); print("channel effect", sorted(((round(e, 4), i) for i, e in enumerate(eff)), reverse=True)[:8], sorted(eff)[:3])
# every number the chapter quotes
r = lambda v: [round(float(x), 4) for x in v]; G, S2, n = o["guide_audio"], o["rec_guide"], 108 * 1920; seg = G[:, n - 3:n + 4]; W1 = o["conv1_w"][0]; e2 = (o["frame108_effect"] ** 2).cumsum(0); at = lambda q: float((e2 < q * e2[-1]).sum()) / 48000
def band_snr(lo, hi):
    A, B = (torch.fft.rfft(x.mean(0)) for x in (G[:, :S2.shape[-1]], S2)); f = torch.fft.rfftfreq(S2.shape[-1], 1 / 48000); m = (f >= lo) & (f < hi); return round(float(10 * torch.log10(A[m].abs().pow(2).sum() / (A[m] - B[m]).abs().pow(2).sum())), 1)
def spectrum_db(floor=-50, n_fft=2048, hop=512):
    """Middle difference in dB between guide and copy, over the cells within `floor` dB of the loudest one."""
    A, B = (torch.stft(x.mean(0), n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs() for x in (G[:, :S2.shape[-1]], S2)); m = A > A.max() * 10 ** (floor / 20); return round(float((20 * torch.log10((A + 1e-5) / (B + 1e-5))).abs()[m].median()), 2)
J = {"spectrum_db": spectrum_db(), "spectrum_db_by_floor": {str(k): spectrum_db(k) for k in (-30, -40, -50, -60)}, "cut": o["cut"], "seg_l": r(seg[0]), "seg_r": r(seg[1]), "w_l": r(W1[0]), "w_r": r(W1[1]), "b": round(float(o["conv1_b"][0]), 4), "out": round(float(o["conv1_out"][0, 64]), 4), "alpha": round(float(o["snake_alpha"].flatten()[0]), 4), "beta": round(float(o["snake_beta"].flatten()[0]), 4), "mean108": [round(float(x), 3) for x in T["guide_latent"][0, :6, 108]], "std108": r(o["std"][:6, 108]),
     "effect_5_95": [at(.05), at(.95)], "channel_effect": r(o["channel_effect"]), "params": o["params"], "snr_by_range": {f"{a}-{b}": band_snr(a, b) for a, b in ((0, 24000), (300, 1000), (1000, 4000), (4000, 8000), (8000, 16000))}}
out.with_name("vae.json").write_text(json.dumps(J, indent=1)); print(json.dumps(J))
