"""spike_blues_words: decompose the gap between the harness recall and the per-line-window recall, from the stored hyps in
results/p1_<song>.json (no ASR). exact = harness metric (exact multiset); fuzzy = WLCS sim>=0.6. Usage: python3 agg2.py"""
import json, sys, statistics as st
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval.textnorm import normalise, recall
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; S = R + "spike_blues_words/results/"
H = {"blues": lambda s: R + f"spike_thin_band/results/harness/bl_a1_k3_s{s}.json", "jazz": lambda s: R + f"spike_voice_newlyrics/results/harness/v1_k3_s{s}.json"}
G = {"blues": R + "spike_thin_band/results/guide_blues_none.json", "jazz": R + "spike_jazz_words/results/guide_a1.json"}
for song, fn in (("blues", "p1_blues.json"), ("jazz", "p1_jazz.json"), ("jazz", "p1_jazzw.json")):
    print("\n(file %s)" % fn)
    d = json.load(open(S + fn)); W = d["words"]
    lines = sorted({w["line"] for w in W}); ref_l = {li: [t for w in W if w["line"] == li for t in w["refs"]] for li in lines}
    allref = [t for li in lines for t in ref_l[li]]
    print(f"\n### {song}\n\n| run | harness (GigaAM, exact, whole song) | windowed exact (sum per line) | windowed exact, windows concatenated | windowed fuzzy | exact-vs-fuzzy gap | harness-vs-windowed-exact gap |\n|---|---|---|---|---|---|---|")
    rows = {}
    for lab, r in d["runs"].items():
        be = "gigaam"; L = {l["line"]: l for l in r["lines"] if l["be"] == be}
        hy = {li: L[li]["hyp"].split() for li in lines}
        ex = sum(recall(ref_l[li], hy[li]) * len(ref_l[li]) for li in lines) / len(allref)
        cat = recall(allref, [w for li in lines for w in hy[li]])
        fz = sum(L[li]["cov"] * len(ref_l[li]) for li in lines) / len(allref)
        if lab == "guide": hv = json.load(open(G[song] if song == "blues" else R + "spike_jazz_words/results/harness/a1_guide.json")) if False else None
        rows[lab] = (ex, cat, fz)
    # harness values
    for lab, (ex, cat, fz) in rows.items():
        if lab == "guide":
            try: h = json.load(open(G[song]))["dims"]["intelligibility"]["asr"]["gigaam"]["word_recall"]
            except Exception: h = float("nan")
        else:
            h = json.load(open(H[song](lab.split("s")[-1])))["dims"]["intelligibility"]["asr"]["gigaam"]["word_recall"]
        print(f"| {lab} | {h:.3f} | {ex:.3f} | {cat:.3f} | {fz:.3f} | {fz-ex:+.3f} | {ex-h:+.3f} |")
    cov = [v for k, v in rows.items() if k != "guide"]
    print(f"\nmedians over covers: windowed exact {st.median(c[0] for c in cov):.3f}, fuzzy {st.median(c[2] for c in cov):.3f}")
