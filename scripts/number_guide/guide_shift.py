"""Does ComfyUI cut the start of our guide before encoding it?  Encodes the guide from several start samples and compares with the latent of the real run.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/guide_shift.py TRACE.pt VAE.pt TAKE.json OUT.json"""
import json, os, sys
from pathlib import Path
tr, vp, take, out = (Path(p).resolve() for p in sys.argv[1:5]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C]; sys.argv = sys.argv[:1]
import torch, nodes                                                            # noqa: E402
import comfy.model_management as mm                                           # noqa: E402
T = torch.load(tr, weights_only=False)["guide_latent"][0].float(); y = torch.load(vp, weights_only=False)["guide_audio"][None]; I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}; n = y.shape[-1]; R = {"samples": n, "left_over": n % 1920, "half": n % 1920 // 2}
with torch.no_grad():
    _, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"]); mm.load_model_gpu(vae.patcher); ae = vae.first_stage_model.float()
    for off in (0, 400, 800, R["half"], 940, 1200, n % 1920):
        m = ae.encoder(vae.process_input(y[..., off:off + n // 1920 * 1920].to("cuda"))).chunk(2, 1)[0][0].float().cpu(); k = min(m.shape[1], T.shape[1]); R[f"cos_start_{off}"] = round(float(torch.cosine_similarity(m[:, :k], T[:, :k], 0).median()), 4)
out.write_text(json.dumps(R, indent=1)); print(json.dumps(R))
