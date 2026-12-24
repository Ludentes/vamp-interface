"""Does docs/number-guide/generator.md quote the trace correctly? Recomputes the worked numbers and looks for each in the text.
Usage: check_generator.py TRACE_DIR [CHAPTER]     exit 1 if a number is missing or a worked sum is wrong."""
import json, math, re, sys
from pathlib import Path
D = Path(sys.argv[1]); C = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/number-guide/generator.md").read_text().replace("−", "-"); Q = json.loads((D / "quoted.json").read_text()); H = json.loads((D / "heads.json").read_text())["heads"]
FLAT = re.sub(' +', ' ', C); bad = []; n = 0
def has(x, why):
    global n; n += 1
    if re.sub(' +', ' ', x) not in FLAT: bad.append(f"{why}: '{x}' not in the chapter")
def true(ok, why):
    global n; n += 1
    if not ok: bad.append(why)
F = Q["frame108"]; T = F["t"] + [0.0]
for k in range(5):
    nx = F["x"][k] + (T[k + 1] - T[k]) * F["v"][k]; follow = (F["x"] + [F["final"]])[k + 1]
    row = f"| {k+1} | {F['t'][k]:.3f} | {F['x'][k]:.3f} | {F['v'][k]:.3f} | " + ("0" if k == 4 else f"{T[k+1]:.3f}") + " | "
    has(row, f"Euler row {k+1}"); shown = float(C.split(row)[1].split(" |")[0]) if row in C else 9; true(abs(shown - nx) < .0021, f"Euler row {k+1} sum {shown} vs {nx:.4f}"); true(abs(nx - follow) < .009, f"Euler row {k+1} does not lead to the next state")
for k, g in enumerate(Q["guess"]): has(f"| {k+1} | {g['t']:.3f} | {g['to_final']:.3f} | {g['to_guide']:.3f} |", f"guess row {k+1}")
Z = Q["tok54"]; has("query   q      " + " ".join(f"{v:.3f}" for v in Z["q"]), "query vector")
for r in Z["rows"]:
    if r["tok"] != 16: has(" ".join(f"{v:.3f}" for v in r["k"]), f"key of token {r['tok']}")
    has(f"{r['dot']:.2f} | {r['score']:.3f} | {r['exp']:,} | {r['w']*100:.1f} %", f"attention row {r['tok']}"); true(abs(r["dot"] / math.sqrt(128) - r["score"]) < .002, f"score {r['tok']}"); true(abs(r["exp"] / Z["sum_exp"] - r["w"]) < 1e-3, f"share {r['tok']}")
has(f"{Z['sum_exp']:,}", "softmax sum"); has("(" + ", ".join(f"{v:.3f}" for v in Z["out"]) + ", …)", "head output"); has("(" + ", ".join(f"{v:.3f}" for v in Z["rows"][0]["v"]) + ")", "value of фл")
m = Q["mod"]; has(f"{m['shift_a']}, {m['scale_a']}, {m['gate_a']}", "attention knobs"); has(f"{m['shift_m']}, {m['scale_m']}, {m['gate_m']}", "feed-forward knobs")
B = Q["backward"]; has(f"{B['loss_before']:.3f}", "loss"); has(f"{B['W_frob']:.1f}", "matrix size"); has(f"{B['grad_W_frob']:.4f}", "gradient size"); true(B["grad_A_frob"] == 0, "A gradient is not zero"); true(round(B["check_grad_B_equals_scaled_gradW_At"] * 100, 1) == .2, "B gradient identity")
for z in B["sgd_on_B"]:
    if z["lr"] >= 10: p = z["rel_update_of_W"] * 100; has(f"| {p:.2g} % | {z['first_order_prediction']:.2g} | " if z["lr"] < 1000 else f"| {p:.0f} % | {z['first_order_prediction']:.2g} | ", f"step size {z['lr']}"); has((f"{z['change']:.2g} |" if z["change"] < 0 else f"+{z['change']:.3f}"), f"measured change {z['lr']}")
E_ = B["grad_W_energy_in_top_r"]; has(f"one direction holds {E_['1']*100:.0f} % of the gradient, 8 hold {E_['8']*100:.0f} %, 64 hold {E_['64']*100:.0f} %", "rank shares"); has(f"{B['peak_gb']:.1f} GB", "memory")
r = 14336; has(f"{r*48:,}", "LoRA per rank"); has(f"{r*48*8/1e6:.1f} M | {r*48*64/1e6:.1f} M | {r*48*64/1575.46e4:.1f} %", "LoRA all"); has(f"{r*5*8/1e6:.1f} M | {r*5*64/1e6:.1f} M | {r*5*64/1575.46e4:.1f} %", "LoRA words only")
h = {(x["layer"], x["head"]): x for x in H}; has(f"{h[(2, 4)]['stare']*100:.0f} % of its attention sits on the stress mark", "layer 2 head 4"); true({k for k, x in h.items() if x["right_word"] > .85} == {(2, 6), (3, 10), (3, 11), (4, 3), (5, 8), (5, 9), (6, 8)}, "the seven reading heads")
true(1640 * 64 == 104960, "N"); w = Z["rows"][0]["w"]; true(round(round(w, 3) * round(1 - w, 3), 3) == .202, "softmax slope")
print(f"{n} checks, {len(bad)} wrong"); print("\n".join(bad)); sys.exit(bool(bad))
