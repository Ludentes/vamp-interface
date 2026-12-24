"""Make covers of one saved batch with something changed inside the generator, encoder jitter off, same seeds. For quick cause-and-effect tests.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/cover_lab.py TAKES_PREFIX OUT_DIR ARM [ARM ...]        TAKES_PREFIX e.g. .../takes/chiA_s (seeds 1-8)
Arms:
  base             nothing changed
  off:L.H,L.H,...  these cross-attention heads (layer.head, from 0) add nothing
  rand7:N          seven random heads of layers 2-6 off, drawn with seed N, never one of the seven reading heads
  heun             the Heun sampler, same steps
  steps:N          N steps instead of 8, starting at the same noise level (start step K*N/8)
  mask:X           the chunk mask is X everywhere (ComfyUI sends 1, the authors 2)
  round:clip       the guide's codes rounded as ACE's authors do (clip, not a second tanh)
  novalue:T        memory token T keeps its key (heads can still look at it) but its content is zero
Arm name in files = the arm with ':' ',' '.' as '-', or NAME=ARM. Writes audio/, takes/ (harness input) and results/arms.json."""
import copy, json, os, random, subprocess, sys
from pathlib import Path
pre, out, arms = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]; C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C, C + "/custom_nodes"]; sys.argv = sys.argv[:1]
import numpy as np, torch                                                     # noqa: E402
import nodes                                                                  # noqa: E402
from comfy_extras import nodes_ace, nodes_audio, nodes_model_advanced         # noqa: E402
import ace_cover_control as ACC                                               # noqa: E402
READ = [(2, 6), (3, 10), (3, 11), (4, 3), (5, 8), (5, 9), (6, 8)]
def heads_off(dec, hs):
    def zero(ix):
        def h(mod, args):
            x = args[0].clone()
            for i in ix: x[..., i * 128:(i + 1) * 128] = 0
            return (x,)
        return h
    return [dec.layers[l].cross_attn.o_proj.register_forward_pre_hook(zero([h for a, h in hs if a == l])) for l in sorted({l for l, _ in hs})]
class Undo:                                                                   # looks like a hook handle
    def __init__(self, f): self.remove = f
def authors_rounding(tokenizer):
    q = tokenizer.quantizer.layers[0]; assert len(tokenizer.quantizer.layers) == 1
    def bound(z): n = q._levels.to(z) - 1; return 2 / n * (n * (z.clamp(-1, 1) + 1) / 2 + .5).floor() - 1
    q.bound = bound; return Undo(lambda: q.__dict__.pop("bound"))
def install(dec, arm, dm=None):
    kind, _, v = arm.partition(":")
    if kind == "base": return [], {}
    if kind == "off": hs = [tuple(map(int, x.split("."))) for x in v.split(",")]; return heads_off(dec, hs), {"heads": hs}
    if kind == "rand7": hs = sorted(random.Random(int(v)).sample([(l, h) for l in range(2, 7) for h in range(16) if (l, h) not in READ], 7)); return heads_off(dec, hs), {"heads": hs}
    if arm == "round:clip": return [authors_rounding(dm.tokenizer)], {}
    if kind == "novalue":
        def h(mod, i, o): o = o.clone(); o[:, int(v)] = 0; return o
        return [l.cross_attn.v_proj.register_forward_hook(h) for l in dec.layers], {"token": int(v)}
    if kind == "heun": return [], {"sampler": {"sampler_name": "heun"}}
    if kind == "steps": return [], {"sampler": {"steps": int(v)}}
    if kind == "mask":
        def h(mod, args, kw): c = kw["context_latents"].clone(); c[..., 64:] = float(v); return args, {**kw, "context_latents": c}
        return [dec.register_forward_pre_hook(h, with_kwargs=True)], {"mask": float(v)}
    raise SystemExit(f"unknown arm {arm}")
takes = [json.loads(Path(f"{pre}{s}.json").read_text()) for s in range(1, 9)]; I = {k: v["inputs"] for k, v in takes[0]["workflow"].items()}; info = {}; F = {}
with torch.no_grad():
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{C}/input/{I['10']['audio']}", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    g = ACC.AceStepEncodeGuide().encode({"waveform": torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy())[None], "sample_rate": 48000}, vae, "off", 0)[0]
    m0 = nodes_model_advanced.ModelSamplingAuraFlow().patch_aura(model, I["5"]["shift"])[0]
    for t in takes:
        W = {k: v["inputs"] for k, v in t["workflow"].items()}; cond = nodes_ace.TextEncodeAceStepAudio15.execute(clip=clip, **{k: v for k, v in W["2"].items() if k != "clip"}).args[0]; neg = nodes.ConditioningZeroOut().zero_out(cond)[0]
        for a in arms:
            name, _, arm = a.rpartition("="); name = name or arm.translate(str.maketrans(":,.", "---"))
            m = ACC.AceStepCoverControl().patch(m0, g, W["20"]["cover_strength"], W["20"]["timbre_mode"], W["20"]["timbre_crop"])[0]; hooks, info[name] = install(m.model.diffusion_model.decoder, arm, m.model.diffusion_model)
            sm = {**{k: v for k, v in W["6"].items() if k not in ("model", "positive", "negative", "latent_image")}, **info[name].get("sampler", {})}
            if sm["steps"] != W["6"]["steps"]: q, r = divmod(W["6"]["start_at_step"] * sm["steps"], W["6"]["steps"]); assert r == 0, "no step at the same noise level"; sm["start_at_step"] = q
            seen = []; ph = m.model.diffusion_model.decoder.register_forward_pre_hook(lambda md, ar, kw: seen.append(round(float(kw["timestep"].flatten()[0]), 4)), with_kwargs=True); hooks = [*hooks, ph]
            lat = nodes.KSamplerAdvanced().sample(model=m, positive=cond, negative=neg, latent_image=g, **sm)[0]; info[name]["noise_levels"] = seen
            for h in hooks: h.remove()
            au = nodes_audio.VAEDecodeAudio.execute(vae, {"samples": lat["samples"]}).args[0]; tag = f"{name}_s{t['seed']}"; f = out / "audio" / f"{tag}.flac"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(au["sample_rate"]), "-i", "-", str(f)], input=np.ascontiguousarray(au["waveform"][0].float().cpu().numpy().T, np.float32).tobytes(), check=True)
            n = copy.deepcopy(t); n.update(tag=tag, cell=name, audio=str(f), jitter="off", lab_arm=arm); (out / "takes" / f"{tag}.json").write_text(json.dumps(n, ensure_ascii=False, indent=1)); F[tag] = lat["samples"].float().cpu().flatten()
names = list(info)
for n in names[1:]: info[n]["latent_cos_to_" + names[0]] = [round(float(torch.cosine_similarity(F[f"{n}_s{s}"], F[f"{names[0]}_s{s}"], 0)), 3) for s in range(1, 9)]
(out / "results" / "arms.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info))
