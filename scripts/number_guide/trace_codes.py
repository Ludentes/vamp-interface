"""How 200 ms of guide become one code and how the code becomes five frames again: every step at «флешки», with ComfyUI's rounding and the authors'.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_codes.py TRACE.pt TAKE.json OUT.json"""
import json, os, sys
from pathlib import Path
tr, take, out = (Path(p).resolve() for p in sys.argv[1:4]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C]; sys.argv = sys.argv[:1]
import torch, nodes                                                            # noqa: E402
import comfy.model_management as mm                                           # noqa: E402
LV = torch.tensor([8, 8, 8, 5, 5, 5]); BASE = torch.tensor([1, 8, 64, 512, 2560, 12800]); J = {}; K = 21           # code 21 = 4.20-4.40 s: the middle of «фле»
cos = lambda a, b: float(torch.cosine_similarity(a.flatten().float(), b.flatten().float(), 0)); r = lambda v, n=6: [round(float(x), 3) for x in v[:n]]
T = torch.load(tr, weights_only=False); I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}
with torch.no_grad():
    model, *_ = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"]); mm.load_model_gpu(model); dm = model.model.diffusion_model; tk, de = dm.tokenizer, dm.detokenizer; q = tk.quantizer; dt = torch.bfloat16
    n_par = lambda m: sum(p.numel() for p in m.parameters()); J["params"] = {"tokenizer": n_par(tk), "detokenizer": n_par(de), "quantizer": n_par(q)}
    g = {}; keep = lambda k: (lambda m, i, o: g.update({k: (o[0] if isinstance(o, tuple) else o).detach().float().cpu()})); hk = [q.project_in.register_forward_hook(keep("six")), q.project_out.register_forward_hook(keep("out2048")), tk.attention_pooler.register_forward_hook(keep("pooled"))]
    lat = T["guide_latent"].to("cuda", dt).movedim(-1, -2); J["latent_shape"] = list(lat.shape); hints, idx = tk.tokenize(lat); J["frames_in"] = [r(lat[0, 5 * K + i]) for i in range(5)]
    for h in hk: h.remove()
    J["shapes"] = {k: list(v.shape) for k, v in g.items()}; z = g["six"].reshape(-1, 6); J["pooled"] = r(g["pooled"].reshape(-1, 2048)[K]); J["raw"] = z[K].tolist(); J["index_comfy"] = int(idx.flatten()[K])
    n = LV.float() - 1; s = 1 + 1 / n; soft = (z / s).tanh() * s; a = soft.clamp(-1, 1); b = soft.tanh(); J["soft"], J["clip"], J["tanh2"] = soft[K].tolist(), a[K].tolist(), b[K].tolist()
    dg = lambda x: (n * (x + 1) / 2 + .5).floor(); J["scaled_clip"], J["scaled_tanh"] = (n * (a + 1) / 2)[K].tolist(), (n * (b + 1) / 2)[K].tolist(); da, db = dg(a), dg(b); J["digits_authors"], J["digits_comfy"] = da[K].int().tolist(), db[K].int().tolist()
    ia, ib = (da * BASE).sum(1).int(), (db * BASE).sum(1).int(); J["index_authors"], J["index_check"] = int(ia[K]), int(ib[K]); J["index_agree"] = float((ib == idx.flatten().cpu()).float().mean()); J["values_authors"], J["values_comfy"] = (2 * da / n - 1)[K].tolist(), (2 * db / n - 1)[K].tolist()
    J["tanh2_ceiling"] = {str(int(l)): float(torch.tensor(1 + 1 / (l - 1.)).tanh()) for l in (8, 5)}; J["distinct_codes"] = {"authors": len(set(ia.tolist())), "comfy": len(set(ib.tolist())), "of": len(ia)}
    dec = lambda ix: de(q.get_output_from_indices(ix.to("cuda")[None, :, None], dtype=dt)).float().cpu()[0]
    ha, hb = dec(ia), dec(ib); L = lat[0].float().cpu(); J["hint_shape"] = list(ha.shape); J["hint_frames_comfy"] = [r(hb[5 * K + i]) for i in range(5)]; J["hint_frames_authors"] = [r(ha[5 * K + i]) for i in range(5)]
    m = min(len(L), len(ha)); cf = lambda x, y: float(torch.cosine_similarity(x[:m], y[:m], -1).median()); J["hint_vs_latent"] = {"authors": cf(ha, L), "comfy": cf(hb, L)}; J["hint_authors_vs_comfy"] = cf(ha, hb); J["hint_len"] = {"latent": float(L.norm(dim=-1).median()), "authors": float(ha.norm(dim=-1).median()), "comfy": float(hb.norm(dim=-1).median())}
    th = T["hints"].float().reshape(-1, 64); J["check_trace_hints"] = {"same as comfy digits": cf(hb, th), "same as authors": cf(ha, th), "min": float(torch.cosine_similarity(hb[:m], th[:m], -1).min())}
    bad = idx.flatten().cpu().long(); J["index_out_of_table"] = int((bad > 63999).sum()); hx = dec(bad.clamp(max=63999)); J["index_16bit"] = {"returned": int(bad[K]), "exact": int(ib[K]), "exact_in_bf16": int(ib[K].to(torch.bfloat16)), "share_exact": float((bad == ib).float().mean()), "share_explained_by_bf16": float((bad == (db.to(torch.bfloat16) * BASE.to(torch.bfloat16)).sum(-1).to(torch.int32)).float().mean()), "hint_from_returned_vs_true": cf(hx, hb)}
    # one step on one digit: how far does the hint move, and does it stay inside its own 200 ms?
    J["step_one_digit"] = []
    for k in range(6):
        d = da.clone(); d[K, k] += 1 if d[K, k] < LV[k] - 1 else -1; h = dec((d * BASE).sum(1).int()); J["step_one_digit"].append([k, round(cos(h[5 * K:5 * K + 5], ha[5 * K:5 * K + 5]), 3), float((h[5 * K + 5:] - ha[5 * K + 5:]).abs().max())])
    J["project_in"] = {"w_shape": list(q.project_in.weight.shape), "row0": r(q.project_in.weight[0].float().cpu())}
out.write_text(json.dumps(J, indent=1)); print(json.dumps(J))
