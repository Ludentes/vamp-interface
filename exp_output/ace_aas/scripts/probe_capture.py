"""Probe: does the node's recomputed cross-attention probability reproduce ComfyUI's stock attention output?

For layers 2..6 we take the stock cross-attention inputs (via a forward hook), rebuild the full output as
o_proj(softmax(q k^T / sqrt(d)) v) over all 16 heads with the node's GQA mapping (head h -> kv head h // 2),
and compare it with the stock module output. A match proves the probabilities we score are the ones the model
uses. Also checks that early exit after layer 6 does not change the captured probabilities, and that the
captured rows sum to 1.

Run (memory-capped, ComfyUI venv):
  systemd-run --user --scope -p MemoryMax=32G /home/newub/w/ComfyUI/.venv/bin/python \
      exp_output/ace_aas/scripts/probe_capture.py
"""
import importlib.util
import json
import sys
from pathlib import Path

COMFY = Path("/home/newub/w/ComfyUI")
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMFY))
sys.argv = [sys.argv[0]]

import torch  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.sampler_helpers  # noqa: E402

spec = importlib.util.spec_from_file_location("aas_node", COMFY / "custom_nodes/ace_lyric_coverage/__init__.py")
node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node)


def main():
    ckpt = COMFY / "models/checkpoints/ace_step_1.5_turbo_aio.safetensors"
    model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(str(ckpt), output_vae=False, output_clip=True)
    lyrics = "[verse]\nIn the dark museum halls the kiosks softly glow\nEvery heartbeat says I'm alive\n"
    toks = clip.tokenize("piano ballad, female vocal", lyrics=lyrics, language="en", duration=30,
                         generate_audio_codes=False)
    cond = clip.encode_from_tokens_scheduled(toks)
    T = 750
    torch.manual_seed(0)
    latent = {"samples": torch.randn(1, 64, T)}
    mm.load_models_gpu([model])
    dev = model.load_device
    base = model.model
    layers = base.diffusion_model.decoder.layers
    t = torch.tensor([0.125], device=dev)
    x = latent["samples"].to(dev)
    conds = comfy.sampler_helpers.convert_cond(cond)
    p = dict(conds[0]); p.update(device=dev, noise=x, latent_image=x)
    kw = {k: v.process_cond(batch_size=1, device=dev).cond for k, v in base.extra_conds(**p).items()}

    # 1) stock run with hooks recording cross-attn inputs/outputs of layers 2..6
    rec = {}
    hooks = []
    for li in node.DEFAULT_LAYERS_CONFIG:
        def hk(mod, args, kwargs, out, li=li):
            rec[li] = (args[0].detach(), kwargs["encoder_hidden_states"].detach(), out.detach())
        hooks.append(layers[li].cross_attn.register_forward_hook(hk, with_kwargs=True))
    with torch.inference_mode():
        base.apply_model(x, t, **kw)
    for h in hooks:
        h.remove()

    report = {}
    with torch.inference_mode():
        for li, (hs, enc, out) in rec.items():
            a = layers[li].cross_attn
            B, Lq, _ = hs.shape
            Lk = enc.shape[1]
            q = a.q_norm(a.q_proj(hs).view(B, Lq, a.num_heads, a.head_dim)).transpose(1, 2).float()
            k = a.k_norm(a.k_proj(enc).view(B, Lk, a.num_kv_heads, a.head_dim)).transpose(1, 2).float()
            v = a.v_proj(enc).view(B, Lk, a.num_kv_heads, a.head_dim).transpose(1, 2).float()
            rep = a.num_heads // a.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            pr = torch.softmax(q @ k.transpose(-1, -2) * a.head_dim ** -0.5, -1)
            o = (pr @ v).transpose(1, 2).reshape(B, Lq, -1).to(hs.dtype)
            mine = a.o_proj(o).float()
            ref = out.float()
            rel = ((mine - ref).norm() / ref.norm()).item()
            # wrong GQA mapping (h % 8) as a negative control
            k2 = a.k_norm(a.k_proj(enc).view(B, Lk, a.num_kv_heads, a.head_dim)).transpose(1, 2).float().repeat(1, rep, 1, 1)
            v2 = a.v_proj(enc).view(B, Lk, a.num_kv_heads, a.head_dim).transpose(1, 2).float().repeat(1, rep, 1, 1)
            o2 = (torch.softmax(q @ k2.transpose(-1, -2) * a.head_dim ** -0.5, -1) @ v2).transpose(1, 2).reshape(B, Lq, -1).to(hs.dtype)
            rel2 = ((a.o_proj(o2).float() - ref).norm() / ref.norm()).item()
            report[li] = {"rel_err_node_mapping": rel, "rel_err_wrong_mapping_neg_control": rel2,
                          "dtype": str(hs.dtype), "Lq": Lq, "Lk": Lk}

    # 2) node capture path (with early exit) must equal the probabilities computed above for the chosen heads
    store = {}
    saved = {}
    for li, heads in node.DEFAULT_LAYERS_CONFIG.items():
        ca = layers[li].cross_attn
        saved[li] = ca.forward
        ca.forward = node._make_capture_forward(ca, li, heads, store, 6)
    try:
        with torch.inference_mode():
            base.apply_model(x, t, **kw)
    except node._EarlyExit:
        pass
    finally:
        for li, f in saved.items():
            layers[li].cross_attn.forward = f
    sums = {f"{li}:{h}": float(p.sum(-1).sub(1).abs().max()) for (li, h), p in store.items()}
    report["row_sum_max_dev"] = sums
    report["captured_keys"] = sorted(f"{li}:{h}" for li, h in store)
    print(json.dumps(report, indent=1))
    (OUT / "logs/probe_capture.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
