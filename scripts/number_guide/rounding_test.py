"""Which rounding turns audio into ACE's codes: ComfyUI's (tanh twice) or the authors' (tanh, then clip)?  Silence, a planner-written song, our guide.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/rounding_test.py TRACE.pt TAKE.json OUT.json"""
import json, os, sys
from pathlib import Path
tr, take, out = (Path(p).resolve() for p in sys.argv[1:4]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C]; sys.argv = sys.argv[:1]
import torch, nodes                                                            # noqa: E402
from comfy_extras import nodes_ace                                            # noqa: E402
from comfy.ldm.ace.ace_step15 import get_silence_latent                       # noqa: E402
import comfy.model_management as mm                                           # noqa: E402
LV = [8, 8, 8, 5, 5, 5]; BASE = [1, 8, 64, 512, 2560, 12800]
digits = lambda i: [(i // b) % l for b, l in zip(BASE, LV)]
def round_(x, clip):
    n = torch.tensor(LV, dtype=torch.float32) - 1; s = 1 + 1 / n; x = (x.float().cpu() / s).tanh() * s
    return ((n * ((x.clamp(-1, 1) if clip else x.tanh()) + 1) / 2) + .5).floor().int()
hist = lambda d: [torch.bincount(d[:, i].long(), minlength=l).tolist() for i, l in enumerate(LV)]
T = torch.load(tr, weights_only=False); I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}; R = {}
with torch.no_grad():
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"])
    enc = {k: v for k, v in I["2"].items() if k != "clip"}; enc.update(generate_audio_codes=True, duration=60.)
    codes = nodes_ace.TextEncodeAceStepAudio15.execute(clip=clip, **enc).args[0][0][1]["audio_codes"]; codes = torch.as_tensor(codes).flatten().tolist(); R["planner_codes"] = len(codes); R["planner_digits"] = hist(torch.tensor([digits(c) for c in codes]))
    mm.load_model_gpu(model); dm = model.model.diffusion_model; tk = dm.tokenizer; dt = torch.bfloat16
    def before(lat):                                                           # latent [1,64,T] -> the six raw numbers per code, before any squashing
        g = {}; h = tk.quantizer.project_in.register_forward_hook(lambda m, i, o: g.update(z=o.detach().float().cpu())); tk.tokenize(lat.to("cuda", dt).movedim(-1, -2)); h.remove(); return g["z"].reshape(-1, 6)
    sil = before(get_silence_latent(750, "cuda")); R["silence_constant"] = [35847, digits(35847)]
    for nm, z in (("silence", sil), ("guide", before(T["guide_latent"]))):
        a, b = round_(z, True), round_(z, False); R[nm] = {"authors": hist(a), "comfyui": hist(b), "same_code": round(float((a == b).all(1).float().mean()), 3), "same_digit": [round(float(x), 3) for x in (a == b).float().mean(0)]}
        if nm == "silence":
            idx = lambda d: (d * torch.tensor(BASE)).sum(1).tolist()
            for k, d in (("authors", a), ("comfyui", b)): v = idx(d); m = max(set(v), key=v.count); R[nm][k + "_most_common"] = [m, digits(m), round(v.count(m) / len(v), 3)]; R[nm][k + "_share_35847"] = round(v.count(35847) / len(v), 3)
        else: R[nm]["raw_word"] = z[20:27].round(decimals=3).tolist(); R[nm]["authors_word"] = a[20:27].tolist(); R[nm]["comfyui_word"] = b[20:27].tolist()
out.write_text(json.dumps(R, indent=1)); print(json.dumps(R))
