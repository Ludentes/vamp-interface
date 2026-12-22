"""spike_blues_words: seed-paired comparison (adapted from diagnosis_recall/paired/paired.py). Arms b0 (shard baseline, reference), fast, cap,
plus the local vocal-only blues covers of spike_thin_band (bl_a1_k3) as the cross-box check. Prints per-seed recall, medians, skipped,
kappa, ACE aas coverage, and per-seed diffs vs b0 with the exact sign-flip p."""
import itertools, json, statistics as st
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; S = R + "spike_blues_words/"
ARMS = {"b0 shard baseline (ref)": (S + "results/harness/b0_s%d.json", S + "aas/b0_s%d.json"),
        "FAST guide 1.5x": (S + "results/harness/fast_s%d.json", S + "aas/fast_s%d.json"),
        "CAP neutral caption": (S + "results/harness/cap_s%d.json", S + "aas/cap_s%d.json"),
        "local vocal-only (thin_band)": (R + "spike_thin_band/results/harness/bl_a1_k3_s%d.json", R + "spike_thin_band/aas/bl_a1_k3_s%d.json")}
def row(h, a, s):
    d = json.load(open(h % s)); i = d["dims"]["intelligibility"]; c = d["dims"]["completeness"]
    return dict(rec=i["word_recall"], wh=i["asr"]["whisper"]["word_recall"], skip=c["skipped_lines"], kappa=d["dims"]["melody"].get("dtw_kappa"),
                aas=json.load(open(a % s))["line_coverage_mean"])
D = {k: {s: row(h, a, s) for s in range(1, 9)} for k, (h, a) in ARMS.items()}
print("| arm | " + " | ".join(f"s{i}" for i in range(1, 9)) + " | median | Whisper median | skipped median | kappa median | aas median |\n" + "|---" * 14 + "|")
for k, v in D.items():
    g = lambda f: [v[s][f] for s in range(1, 9)]
    print(f"| {k} | " + " | ".join(f"{x:.2f}" for x in g("rec")) + f" | {st.median(g('rec')):.3f} | {st.median(g('wh')):.3f} | {st.median(g('skip')):.1f} | {st.median(g('kappa')):.2f} | {st.median(g('aas')):.3f} |")
def perm_p(d):
    obs = abs(sum(d)); n = 0
    for sg in itertools.product((1, -1), repeat=len(d)): n += abs(sum(s * x for s, x in zip(sg, d))) >= obs - 1e-12
    return n / 2 ** len(d)
ref = D["b0 shard baseline (ref)"]
print("\nPaired against the shard baseline (arm - b0, per seed)\n\n| arm | median diff | mean diff | arm better / worse | sign-flip p |\n|---|---|---|---|---|")
for k, v in D.items():
    if v is ref: continue
    d = [v[s]["rec"] - ref[s]["rec"] for s in range(1, 9)]
    print(f"| {k} | {st.median(d):+.3f} | {st.mean(d):+.3f} | {sum(x>0 for x in d)} / {sum(x<0 for x in d)} | {perm_p(d):.3f} |")
