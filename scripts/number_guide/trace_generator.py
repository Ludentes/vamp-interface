"""Trace one ACE cover for the number guide: re-run a saved take outside the server and keep the real tensors around one word.

Run with ComfyUI's python, from anywhere:
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_generator.py TAKE.json OUT_DIR T0 T1 [JITTER_SEED]
T0 T1 = the word's start and end in seconds. JITTER_SEED (default 0) seeds the VAE encoder's sampling, which ComfyUI leaves
unseeded: the same take seed gives a slightly different take every time. Writes OUT_DIR/trace.pt (tensors) and OUT_DIR/check.json (does the re-run
reproduce the saved take?). Nothing is trained.
"""
import json, sys, os
from pathlib import Path
take_p, out_p, T0, T1 = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), float(sys.argv[3]), float(sys.argv[4])
JIT = int(sys.argv[5]) if len(sys.argv) > 5 else 0
COMFY = Path("/home/newub/w/ComfyUI"); os.chdir(COMFY); sys.argv = sys.argv[:1]
sys.path[:0] = [str(COMFY), str(COMFY / "custom_nodes")]
import subprocess, torch, numpy as np                 # noqa: E402
import nodes, folder_paths                            # noqa: E402,F401
from comfy_extras import nodes_ace, nodes_audio, nodes_model_advanced  # noqa: E402
import ace_cover_control as ACC                       # noqa: E402

take = json.loads(take_p.read_text()); wf = take["workflow"]; I = {k: v["inputs"] for k, v in wf.items()}
def read(p, rate=48000):                              # ffmpeg, because ComfyUI's environment has no soundfile
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "f32le", "-ac", "2", "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy(), rate
f16 = lambda t: t.detach().float().cpu().half()
f32 = lambda t: t.detach().float().cpu()
FULL = 0                                              # the step whose full-song attention is kept: the first we run
TR = {"steps": [], "full_step": FULL}

with torch.no_grad():
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"])
    enc = {k: v for k, v in I["2"].items() if k != "clip"}
    cond = nodes_ace.TextEncodeAceStepAudio15.execute(clip=clip, **enc).args[0]
    toks = clip.tokenize(enc["tags"], lyrics=enc["lyrics"], bpm=enc["bpm"], duration=enc["duration"], timesignature=int(enc["timesignature"]),
                         language=enc["language"], keyscale=enc["keyscale"], seed=enc["seed"], generate_audio_codes=False)
    tk = clip.tokenizer.qwen3_06b.tokenizer
    for name in ("lyrics", "qwen3_06b"):
        ids = [int(p[0]) for p in toks[name][0]]
        TR[f"ids_{name}"] = ids; TR[f"str_{name}"] = [tk.decode([i]) for i in ids]
    neg = nodes.ConditioningZeroOut().zero_out(cond)[0]
    m = nodes_model_advanced.ModelSamplingAuraFlow().patch_aura(model, I["5"]["shift"])[0]
    y, sr = read(COMFY / "input" / I["10"]["audio"])
    torch.manual_seed(JIT); guide = nodes_audio.VAEEncodeAudio.execute(vae, {"waveform": torch.from_numpy(y.T)[None], "sample_rate": sr}).args[0]
    TR["guide_latent"] = f32(guide["samples"])
    m = ACC.AceStepCoverControl().patch(m, guide, I["20"]["cover_strength"], I["20"]["timbre_mode"], I["20"]["timbre_crop"])[0]
    dm = m.model.diffusion_model; dec = dm.decoder
    a, b = int(T0 * 12.5), int(np.ceil(T1 * 12.5)) + 1            # generator tokens (80 ms each) that cover the word
    TR["token_span"] = (a, b); cur, hooks = {}, []

    def dec_pre(mod, args, kw):
        cur.clear(); cur.update(x=f32(kw["hidden_states"]), t=float(kw["timestep"].flatten()[0]), layers=[None] * len(dec.layers),
                                xattn=[None] * len(dec.layers), xq={}, sattn={}, norms=[None] * len(dec.layers))
        if "memory_raw" not in TR:
            TR["memory_raw"] = f32(kw["encoder_hidden_states"]); TR["context"] = f32(kw["context_latents"])
    def dec_post(mod, args, kw, out):
        cur["v"] = f32(out); TR["steps"].append(dict(cur))
    hooks += [dec.register_forward_pre_hook(dec_pre, with_kwargs=True), dec.register_forward_hook(dec_post, with_kwargs=True)]
    hooks.append(dec.proj_in.register_forward_hook(lambda md, i, o: cur.__setitem__("patched", f32(o[..., a:b]))))
    hooks.append(dec.condition_embedder.register_forward_hook(lambda md, i, o: TR.update(memory=f32(o))))
    hooks.append(dec.time_embed.register_forward_hook(lambda md, i, o: cur.update(temb=f32(o[0]), tproj=f32(o[1]))))

    def layer_post(i):
        def h(md, args, kw, o):
            x = kw["hidden_states"]
            if i == 3: cur["mod"] = f32(md.scale_shift_table.to(kw["temb"].device).float() + kw["temb"].float())[0]   # shift, scale, gate: attention, then feed-forward
            cur["layers"][i] = f16(o[:, a:b]); cur["norms"][i] = (float(x.float().norm(dim=-1).mean()), float(o.float().norm(dim=-1).mean()))
        return h
    def xattn_pre(i):                                    # recompute the softmax ourselves: the fast kernel does not return it
        def h(md, args, kw):
            x = args[0]; mem = kw["encoder_hidden_states"]; B, T, _ = x.shape; L = mem.shape[1]
            q = md.q_norm(md.q_proj(x).view(B, T, 16, 128)).transpose(1, 2).float()
            k = md.k_norm(md.k_proj(mem).view(B, L, 8, 128)).transpose(1, 2).float().repeat_interleave(2, dim=1)
            w = torch.softmax(q @ k.transpose(-1, -2) / 128 ** .5, -1)[0]                 # [16, T, L]
            val = md.v_proj(mem).view(B, L, 8, 128).transpose(1, 2).float().repeat_interleave(2, dim=1)
            if len(TR["steps"]) == FULL:                    # how long is the vector each head would add per token, and what it does add (all frames)
                TR.setdefault("val_norm", {})[i] = f16(val[0].norm(dim=-1)); TR.setdefault("head_out_norm", {})[i] = f16((w @ val[0]).norm(dim=-1).mean(-1))
            for hl, hh in ((3, 10), (2, 4)):             # raw vectors for the worked examples: a head that follows the words, one that stares
                if i == hl: cur.setdefault("hand", {})[(hl, hh)] = {"x": f32(x[0, a:b]), "q": f32(q[0, hh, a:b]), "k": f32(k[0, hh]), "val": f32(val[0, hh]), "w": f32(w[hh, a:b]), "out": f32(w[hh, a:b] @ val[0, hh])}
            cur["xattn"][i] = f16(w[:, a:b]); cur["xq"][i] = f16(w.max(-1).values.mean(-1))
            if len(TR["steps"]) == FULL: TR.setdefault("xattn_full", {})[i] = f16(w)       # one step, all frames
        return h
    for i, l in enumerate(dec.layers):
        hooks += [l.register_forward_hook(layer_post(i), with_kwargs=True), l.cross_attn.register_forward_pre_hook(xattn_pre(i), with_kwargs=True)]

    s = {k: v for k, v in I["6"].items() if k not in ("model", "positive", "negative", "latent_image")}
    lat = nodes.KSamplerAdvanced().sample(model=m, positive=cond, negative=neg, latent_image=guide, **s)[0]
    for h in hooks: h.remove()
    TR["final_latent"] = f32(lat["samples"])
    # codes of the guide: exact indices need float32 (bf16 cannot hold integers up to 63,999)
    g = guide["samples"].to(dm.null_condition_emb.device if False else "cuda").to(torch.bfloat16).movedim(-1, -2)
    g = torch.nn.functional.pad(g, (0, 0, 0, (-g.shape[1]) % 5))
    tz = dm.tokenizer; grab = {}
    h1 = tz.quantizer.layers[0].register_forward_hook(lambda md, i, o: grab.update(z=f32(i[0]), code=f32(o[0])))
    q, _ = tz.tokenize(g); h1.remove(); L = torch.tensor([8, 8, 8, 5, 5, 5.])
    TR["fsq_in"], TR["fsq_code"] = grab["z"], grab["code"]; TR["fsq_digits"] = torch.round((grab["code"] + 1) / 2 * (L - 1)).int()
    TR["hints"] = f32(dm.detokenizer(q))
    au = nodes_audio.VAEDecodeAudio.execute(vae, {"samples": lat["samples"]}).args[0]
    TR["audio"] = f32(au["waveform"])[0]; TR["sr"] = au["sample_rate"]

ref, rsr = read(take["audio"]); new = TR["audio"].numpy().T; n = min(len(ref), len(new)); e = new[:n] - ref[:n]
chk = {"jitter_seed": JIT, "take": str(take_p), "word_s": [T0, T1], "tokens": [a, b], "sr": [rsr, TR["sr"]], "len": [len(ref), len(new)], "corr": float(np.corrcoef(ref[:n].ravel(), new[:n].ravel())[0, 1]),
       "max_abs_diff": float(np.abs(e).max()), "snr_db": float(10 * np.log10((ref[:n] ** 2).mean() / max((e ** 2).mean(), 1e-20))), "sigmas": [x["t"] for x in TR["steps"]],
       "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
out_p.mkdir(parents=True, exist_ok=True); torch.save(TR, out_p / "trace.pt"); (out_p / "check.json").write_text(json.dumps(chk, indent=1))
print(json.dumps(chk, indent=1)); print({k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in TR.items()})
