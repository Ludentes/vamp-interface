"""Figures and quoted numbers for docs/number-guide/generator.md, from the saved trace. Run with a python that has torch and matplotlib.
Usage: figures_generator.py TRACE_DIR IMG_DIR [OTHER_SEEDS.pt]      Also writes TRACE_DIR/quoted.json (every number the chapter quotes)."""
import json, sys
from pathlib import Path
import torch, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, O = Path(sys.argv[1]), Path(sys.argv[2]); T = torch.load(D / "trace.pt", weights_only=False); Hd = json.load(open(D / "heads.json")); B = json.load(open(D / "backward.json")); BT = torch.load(D / "backward.pt", weights_only=False)
s = T["str_lyrics"]; a, b = T["token_span"]; plt.rcParams.update({"font.size": 9, "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
show = lambda x: {"\u0301": "´ (stress)", "\n": "↵"}.get(x, x.replace("\n", "↵").strip() or "␣")
# 1. one head spelling the word
w = T["steps"][0]["hand"][(3, 10)]["w"][:, 24:33].numpy(); fig, ax = plt.subplots(figsize=(8, 3.6)); ax.imshow(w.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_yticks(range(9), [show(s[i]) for i in range(24, 33)]); ax.set_xticks(range(b - a), [f"{j*.08:.2f}" for j in range(a, b)], rotation=60); ax.set_xlabel("time in the cover, s (one column = one generator token = 80 ms)")
[ax.text(x, y, f"{w[x,y]*100:.0f}", ha="center", va="center", fontsize=7, color="white" if w[x, y] > .5 else "#333") for x in range(b - a) for y in range(9) if w[x, y] >= .1]
ax.set_title("Layer 3, head 10, first step: % of attention on each lyric token", loc="left"); fig.tight_layout(); fig.savefig(O / "attention-word.png"); plt.close()
# 2. a head that follows, a head that stares: whole song
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for x, (l, h, n) in zip(ax, ((3, 10, "follows the words"), (2, 4, "stares at one token"))):
    x.imshow(T["xattn_full"][l][h].float()[:, :269].T.numpy() ** .5, aspect="auto", cmap="magma", origin="lower", extent=[0, 65.6, 0, 269]); x.set_title(f"Layer {l}, head {h}: {n}", loc="left"); x.set_xlabel("time in the cover, s")
ax[0].set_ylabel("word token: first word (bottom) to last (top)"); fig.tight_layout(); fig.savefig(O / "attention-two-heads.png"); plt.close()
# 3. all 384 heads
g = np.zeros((24, 16)); st = np.zeros((24, 16))
for r in Hd["heads"]: g[r["layer"], r["head"]] = r["on"]; st[r["layer"], r["head"]] = r["stare"]
fig, ax = plt.subplots(1, 2, figsize=(9, 5))
for x, m, n in zip(ax, (g, st), ("On the word being sung (average over the song)", "On the head's favourite single token")):
    im = x.imshow(m, cmap="viridis", vmin=0, vmax=.8, aspect="auto"); x.set_title(n, loc="left"); x.set_xlabel("head"); x.set_ylabel("layer"); x.set_yticks(range(0, 24, 2)); x.set_xticks(range(0, 16, 2))
fig.colorbar(im, ax=ax, shrink=.7); fig.savefig(O / "all-heads.png", bbox_inches="tight"); plt.close()
# 4. the state after every step
f0, f1 = a * 2, b * 2; X = [T["steps"][k]["x"][0, f0:f1].T.numpy() for k in range(5)] + [T["final_latent"][0, :, f0:f1].numpy()]; fig, ax = plt.subplots(1, 6, figsize=(10, 4), sharey=True)
for k, (x, m) in enumerate(zip(ax, X)):
    x.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, extent=[f0 / 25, f1 / 25, 64, 0]); x.set_title("start\nt = 0.833" if k == 0 else f"after step {k}\nt = " + ("0" if k == 5 else f"{T['steps'][k]['t']:.3f}"), fontsize=8); x.set_xlabel("time, s")
ax[0].set_ylabel("latent channel"); fig.tight_layout(); fig.savefig(O / "state-steps.png"); plt.close()
# 5. the gradient is low rank, and how far a step may go
sv = torch.linalg.svdvals(BT["grad_W"]); en = (sv ** 2).cumsum(0) / (sv ** 2).sum(); fig, ax = plt.subplots(1, 2, figsize=(9, 3.3)); ax[0].semilogx(range(1, 2049), en * 100, lw=2); ax[0].set_xlabel("number of directions kept (rank)"); ax[0].set_ylabel("% of the gradient kept"); ax[0].set_ylim(0, 102)
for r in (1, 8, 64): ax[0].annotate(f"rank {r}: {en[r-1]*100:.0f}%", (r, en[r - 1] * 100), xytext=(8, -14), textcoords="offset points"); ax[0].plot(r, en[r - 1] * 100, "o", color="C1")
q = [z for z in B["sgd_on_B"] if z["lr"] >= 1]; xs = [z["rel_update_of_W"] * 100 for z in q]; ax[1].axhline(0, color="#999", lw=.8); ax[1].plot(xs, [z["change"] for z in q], "o-", label="measured"); ax[1].plot(xs, [z["first_order_prediction"] for z in q], "s--", label="what the gradient promised"); ax[1].set_xscale("log"); ax[1].set_yscale("symlog", linthresh=1e-5); ax[1].set_ylim(-.1, 1.5)
ax[1].set_xlabel("size of the update, % of the matrix"); ax[1].set_ylabel("change of the loss"); ax[1].legend(frameon=False); fig.tight_layout(); fig.savefig(O / "gradient.png"); plt.close()
# quoted numbers
co = lambda x, y: round(float(torch.cosine_similarity(x.flatten(), y.flatten(), 0)), 3)
H = T["steps"][0]["hand"][(3, 10)]; j = 54 - a; q = H["q"][j]; sc = H["k"] @ q / 128 ** .5; e = sc.exp(); r3 = lambda v: [round(float(z), 3) for z in v]; Z = {}
Z["frame108"] = {"z": round(float(T["guide_latent"][0, 0, 108]), 3), "x": r3([S["x"][0, 108, 0] for S in T["steps"]]), "v": r3([S["v"][0, 108, 0] for S in T["steps"]]), "final": round(float(T["final_latent"][0, 0, 108]), 3), "t": r3([S["t"] for S in T["steps"]])}
Z["tok54"] = {"q": r3(q[:8]), "rows": [{"tok": i, "text": s[i], "k": r3(H["k"][i, :8]), "dot": round(float(H["k"][i] @ q), 2), "score": round(float(sc[i]), 3), "exp": round(float(e[i])), "w": round(float(H["w"][j, i]), 4), "v": r3(H["val"][i, :4])} for i in (26, 27, 21, 16, 28)], "sum_exp": round(float(e.sum())), "out": r3(H["out"][j, :4])}
co = lambda x, y: round(float(torch.cosine_similarity(x.flatten(), y.flatten(), 0)), 3); fin = T["final_latent"][0].T; gz = T["guide_latent"][0].T
Z["guess"] = [{"t": round(S["t"], 3), "to_final": co(S["x"][0] - S["t"] * S["v"][0], fin), "to_guide": co(S["x"][0] - S["t"] * S["v"][0], gz)} for S in T["steps"]]; Z["final_to_guide"] = co(fin, gz)
Z["mod"] = {n: round(float(m.pow(2).mean().sqrt()), 2) for n, m in zip(("shift_a", "scale_a", "gate_a", "shift_m", "scale_m", "gate_m"), T["steps"][0]["mod"])}
L = len(s); X = T["xattn_full"]; Z["mass_caption"] = [round(float(X[l].float()[:, :, L + 1:].sum(-1).mean()), 3) for l in range(24)]; Z["codes"] = T["fsq_digits"][0, 20:27].tolist()
Z["pred_err"] = [round(float((S["v"][0] ** 2).mean()), 3) for S in T["steps"]]; Z["backward"] = {k: v for k, v in B.items() if k not in ("grad_W_top_singular",)}
x1 = BT["x1"]; Z["loss_if_v_is_zero"] = round(float(((x1 - BT["x0"]) ** 2).mean()), 3); Z["fl_e_by_step"] = [[round(float(S["hand"][(3, 10)]["w"][j, i]) * 100) for i in (26, 27)] for S in T["steps"]]
Z["frame108"]["noise"] = round((Z["frame108"]["x"][0] - (1 - T["steps"][0]["t"]) * float(T["guide_latent"][0, 0, 108])) / T["steps"][0]["t"], 3)
Z["shifted_self"] = [co(fin[k:], fin[:-k]) for k in (50, 200, 400, 800)]; Z["shifted_guide"] = [co(fin[k:], gz[:-k]) for k in (50, 200, 400, 800)]
vn, w4 = T["val_norm"][2][4].float(), T["xattn_full"][2][4].float(); Z["head4"] = {"share": round(float(w4[:, 28].mean()), 3), "min": round(float(w4[:, 28].min()), 3), "max": round(float(w4[:, 28].max()), 3), "value_len": round(float(vn[28]), 2), "median_len": round(float(vn.median()), 2)}
Z["typical_value_ratio"] = round(float(torch.stack([T["val_norm"][l].float()[:, 28] / T["val_norm"][l].float().median(1).values for l in range(24)]).median()), 2)
Z["share_favourite_28"] = sum(r["stare_token"] == 28 for r in Hd["heads"]); Z["median_stare"] = round(float(np.median([r["stare"] for r in Hd["heads"]])), 3); Z["max_stare"] = max(r["stare"] for r in Hd["heads"])
al = torch.cat([T["xattn_full"][l].float() for l in range(24)]); Z["head10_grad_share"] = B["grad_W_share_by_head"][10]; A = BT["A"]; Qa = torch.linalg.qr(A.T)[0]; Z["random_A_catches"] = round(float(((BT["grad_W"] @ Qa) ** 2).sum() / (BT["grad_W"] ** 2).sum()), 4)
if len(sys.argv) > 3: OS = torch.load(sys.argv[3]); g1 = T["steps"][0]["x"][0] - T["steps"][0]["t"] * T["steps"][0]["v"][0]; Z["guess1_to_other_seeds"] = [co(g1, o[0].T) for o in OS.values()]; Z["final_to_other_seeds"] = [co(fin, o[0].T) for o in OS.values()]
(D / "quoted.json").write_text(json.dumps(Z, ensure_ascii=False, indent=1)); print(json.dumps({k: v for k, v in Z.items()}, ensure_ascii=False)[:7000])
