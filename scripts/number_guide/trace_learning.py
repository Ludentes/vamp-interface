"""Two real gradients for the learning chapter: (A) through the rounding of code 21, (B) from a sound loss back through the frozen sound decoder to the latent. 32-bit. Nothing is saved back.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_learning.py TRACE.pt TAKE.json OUT.json"""
import json, os, sys
from pathlib import Path
tr, take, out = (Path(p).resolve() for p in sys.argv[1:4]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C]; sys.argv = sys.argv[:1]
import torch, nodes                                                            # noqa: E402
import comfy.model_management as mm                                           # noqa: E402
T = torch.load(tr, weights_only=False); I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}; K = 21; J = {}; r = lambda v: [float(f"{x:.4g}") for x in v]
model, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"])
with torch.inference_mode(False):
    # A. code 21: raw six numbers -> soft tanh -> clip or tanh -> floor -> 2048 -> five frames; loss = squared distance to the five frames of the guide latent
    mm.load_model_gpu(model); dm = model.model.diffusion_model; tk, de = dm.tokenizer, dm.detokenizer; q = tk.quantizer; [p.requires_grad_(False) for p in dm.parameters()]; g = {}
    h = q.project_in.register_forward_hook(lambda m, i, o: g.update(z=o.detach().float())); lat = T["guide_latent"].to("cuda", torch.bfloat16).movedim(-1, -2)
    with torch.no_grad(): tk.tokenize(lat)
    h.remove(); Z = g["z"].reshape(-1, 6).clone(); n = torch.tensor([8, 8, 8, 5, 5, 5.], device="cuda") - 1; s = 1 + 1 / n; tgt = lat.float()[0, 5 * K:5 * K + 5].clone()
    for nm in ("authors", "comfy"):
        z = Z[K].clone().requires_grad_(True); soft = (z / s).tanh() * s; b = soft.clamp(-1, 1) if nm == "authors" else soft.tanh(); u = n * (b + 1) / 2 + .5; v = 2 / n * (u + (u.floor() - u).detach()) - 1; v.retain_grad()
        f = de(q.project_out(v.to(torch.bfloat16))[None, None]).float()[0]; L = ((f - tgt) ** 2).mean(); L.backward()
        J[nm] = {"loss": float(L), "value": r(v.tolist()), "push_on_value": r(v.grad.tolist()), "slope_soft": r((1 - (z / s).tanh() ** 2).tolist()), "slope_bound": r(((soft.abs() < 1).float() if nm == "authors" else 1 - soft.tanh() ** 2).tolist()), "push_on_raw": r(z.grad.tolist())}
    soft = (Z / s).tanh() * s; J["share_clipped"] = r((soft.abs() >= 1).float().mean(0).tolist()); J["share_clipped_all"] = float((soft.abs() >= 1).float().mean())
    # B. sound decoder: loss = -log energy of 4.2-4.4 s of the song in one band; gradient to every latent number; does one small step do what it promises?
    mm.unload_all_models(); mm.load_model_gpu(vae.patcher); ae = vae.first_stage_model; ae.float(); [p.requires_grad_(False) for p in ae.parameters()]; a0, a1 = 85, 131; x = T["final_latent"][:, :, a0:a1].float().to("cuda").clone().requires_grad_(True)
    A, B = (int((t - a0 / 25) * 48000) for t in (4.2, 4.4)); win = torch.hann_window(2048, device="cuda"); fr = torch.fft.rfftfreq(2048, 1 / 48000).to("cuda"); band = (fr >= 2000) & (fr < 4000)
    def loss(l): y = ae.decoder(l)[0].mean(0)[A:B]; S = torch.stft(y, 2048, 512, window=win, return_complex=True).abs() ** 2; return -torch.log(S[band].sum() + 1e-9)
    L = loss(x); L.backward(); G = x.grad[0]; per = G.norm(dim=0); J["dec"] = {"loss": float(L), "grad_size": float(G.norm()), "latent_size": float(x.norm()), "frames": [a0 + int(i) for i in per.topk(5).indices], "share_4.2_4.4": float((G[:, 105 - a0:110 - a0] ** 2).sum() / (G ** 2).sum()), "share_4.1_4.5": float((G[:, 102 - a0:113 - a0] ** 2).sum() / (G ** 2).sum()), "top_channels": [int(i) for i in G.norm(dim=1).topk(5).indices], "steps": []}
    with torch.no_grad():
        for rel in (.0001, .001, .01, .1, .3): d = -G / G.norm() * x.norm() * rel; l1 = float(loss(x + d[None])); J["dec"]["steps"].append({"rel": rel, "promised_db": float(-(G * d).sum()) * 4.3429, "measured_db": (float(L) - l1) * 4.3429})
out.write_text(json.dumps(J, indent=1)); print(json.dumps(J))
