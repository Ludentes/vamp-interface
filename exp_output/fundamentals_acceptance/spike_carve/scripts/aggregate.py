"""spike_carve table. Run from repo root: python3 aggregate.py > results/table.md"""
import json, statistics as st
T = "exp_output/fundamentals_acceptance/spike_carve"; S = range(1, 9)
D = [json.load(open(f"{T}/results/harness/c1_k3_s{s}.json"))["dims"] for s in S]
sw = json.load(open(f"{T}/results/swing.json")); vs = json.load(open(f"{T}/results/swing_vocal_c1.json"))
aas = [json.load(open(f"{T}/aas/c1_k3_s{s}.json"))["line_coverage_mean"] for s in S]
g = json.load(open(f"{T}/results/guide_c1.json"))["dims"]; cl = json.load(open(f"{T}/guides/jazz_ru_a1_tr5_pexp60fixvib_c1_acc-texture.json"))["clearance"]
m = lambda x: round(st.median(x), 3)
rows = {"recall": [d["intelligibility"]["word_recall"] for d in D], "gigaam": [d["intelligibility"]["asr"]["gigaam"]["word_recall"] for d in D],
 "whisper": [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D], "skipped": [d["completeness"]["skipped_lines"] for d in D],
 "kappa": [d["melody"]["dtw_kappa"] for d in D], "aas": aas, "mix_swing": [sw[f"c1_k3_s{s}"]["ratio"] for s in S], "vocal_swing": [vs[f"c1_s{s}"]["ratio"] for s in S]}
print("| per-take | " + " | ".join(f"s{s}" for s in S) + " | median |\n|---|" + "---|" * 9)
for k, v in rows.items(): print(f"| {k} | " + " | ".join(str(round(x, 3)) for x in v) + f" | {m(v)} |")
print("\nrecall range", min(rows["recall"]), max(rows["recall"]))
print("guide recall/skipped", g["intelligibility"]["word_recall"], g["completeness"]["skipped_lines"], "guide mix swing", sw["guide_c1"]["ratio"])
print("clearance", json.dumps(cl))
