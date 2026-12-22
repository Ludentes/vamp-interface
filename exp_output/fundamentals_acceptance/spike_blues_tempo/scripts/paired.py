"""spike_blues_tempo: seed-paired comparison. Reference b0 and FAST from spike_blues_words, arms T90 / T76 here.
Prints per-seed recall, medians (recall, Whisper, skipped, kappa, aas) and paired diffs vs b0 and vs FAST with exact sign-flip p."""
import itertools, json, statistics as st
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; W = R + "spike_blues_words/"; T = R + "spike_blues_tempo/"
ARMS = {"b0 shard baseline (ref)": (W + "results/harness/b0_s%d.json", W + "aas/b0_s%d.json"),
        "FAST guide x1.5 (stretch)": (W + "results/harness/fast_s%d.json", W + "aas/fast_s%d.json"),
        "T90 (re-drafted 90 bpm)": (T + "results/harness/t90_s%d.json", T + "aas/t90_s%d.json"),
        "T76 (re-drafted 76 bpm)": (T + "results/harness/t76_s%d.json", T + "aas/t76_s%d.json")}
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
for refname in ("b0 shard baseline (ref)", "FAST guide x1.5 (stretch)"):
    ref = D[refname]
    print(f"\nPaired against {refname} (arm - ref, per seed)\n\n| arm | median diff | mean diff | arm better / worse | sign-flip p |\n|---|---|---|---|---|")
    for k, v in D.items():
        if v is ref or (refname.startswith("FAST") and k.startswith("b0")): continue
        d = [v[s]["rec"] - ref[s]["rec"] for s in range(1, 9)]
        print(f"| {k} | {st.median(d):+.3f} | {st.mean(d):+.3f} | {sum(x>0 for x in d)} / {sum(x<0 for x in d)} | {perm_p(d):.3f} |")
