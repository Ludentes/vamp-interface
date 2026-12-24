"""How much does the audio encoder's unseeded noise change a cover? Same take seeds, three arms: jitOff (encoder mean), jitA, jitB (noise seeds 1, 2).
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/jitter_test.py TAKES_PREFIX OUT_DIR      e.g. .../takes/chiA_s
Writes OUT_DIR/audio/*.flac, OUT_DIR/takes/*.json (harness input) and OUT_DIR/results/latents.json (how alike the latents and the audio are)."""
import copy, itertools, json, os, subprocess, sys
from pathlib import Path
pre, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C, C + "/custom_nodes"]; sys.argv = sys.argv[:1]
import numpy as np, torch                                                     # noqa: E402
import nodes                                                                  # noqa: E402
from comfy_extras import nodes_ace, nodes_audio, nodes_model_advanced         # noqa: E402
import ace_cover_control as ACC                                               # noqa: E402
takes = [json.loads(Path(f"{pre}{s}.json").read_text()) for s in range(1, 9)]; I = {k: v["inputs"] for k, v in takes[0]["workflow"].items()}
with torch.no_grad():
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{C}/input/{I['10']['audio']}", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    wav = {"waveform": torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy())[None], "sample_rate": 48000}; G = {}
    for arm, js in (("jitOff", None), ("jitA", 1), ("jitB", 2)):
        vae.first_stage_model.sample_latent = js is not None; torch.manual_seed(js or 0); G[arm] = nodes_audio.VAEEncodeAudio.execute(vae, wav).args[0]
    m0 = nodes_model_advanced.ModelSamplingAuraFlow().patch_aura(model, I["5"]["shift"])[0]; F, A = {}, {}
    for t in takes:
        W = {k: v["inputs"] for k, v in t["workflow"].items()}; cond = nodes_ace.TextEncodeAceStepAudio15.execute(clip=clip, **{k: v for k, v in W["2"].items() if k != "clip"}).args[0]; neg = nodes.ConditioningZeroOut().zero_out(cond)[0]
        for arm, g in G.items():
            m = ACC.AceStepCoverControl().patch(m0, g, W["20"]["cover_strength"], W["20"]["timbre_mode"], W["20"]["timbre_crop"])[0]
            lat = nodes.KSamplerAdvanced().sample(model=m, positive=cond, negative=neg, latent_image=g, **{k: v for k, v in W["6"].items() if k not in ("model", "positive", "negative", "latent_image")})[0]
            a = nodes_audio.VAEDecodeAudio.execute(vae, {"samples": lat["samples"]}).args[0]; y = a["waveform"][0].float().cpu().numpy().T; tag = f"{arm}_s{t['seed']}"; f = out / "audio" / f"{tag}.flac"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(a["sample_rate"]), "-i", "-", str(f)], input=np.ascontiguousarray(y, np.float32).tobytes(), check=True)
            n = copy.deepcopy(t); n.update(tag=tag, cell=arm, audio=str(f)); (out / "takes" / f"{tag}.json").write_text(json.dumps(n, ensure_ascii=False, indent=1)); F[tag] = lat["samples"].float().cpu().flatten(); A[tag] = y.ravel()
res = {f"{x}~{y}": [{"seed": t["seed"], "latent_cos": round(float(torch.cosine_similarity(F[f"{x}_s{t['seed']}"], F[f"{y}_s{t['seed']}"], 0)), 3), "audio_corr": round(float(np.corrcoef(A[f"{x}_s{t['seed']}"], A[f"{y}_s{t['seed']}"])[0, 1]), 3)} for t in takes] for x, y in itertools.combinations(G, 2)}
res["guide_rms"] = {"signal": float(G["jitOff"]["samples"].pow(2).mean().sqrt()), "jitter": float((G["jitA"]["samples"] - G["jitOff"]["samples"]).pow(2).mean().sqrt())}
(out / "results" / "latents.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
