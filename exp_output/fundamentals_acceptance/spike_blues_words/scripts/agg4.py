"""spike_blues_words: ACE's own per-line alignment (aas json 'lines': path_frames, path_conf, coverage, start/end) next to the
windowed ASR coverage per line, 8 seeds. Usage: python3 agg4.py blues|jazz"""
import json, sys, statistics as st
import numpy as np
song = sys.argv[1]
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; S = R + "spike_blues_words/results/"
A = {"blues": R + "spike_thin_band/aas/bl_a1_k3_s%d.json", "jazz": R + "spike_voice_newlyrics/aas/v1_k3_s%d.json"}[song]
pre = {"blues": "bl_s", "jazz": "jz_s"}[song]
d = json.load(open(S + f"p1_{song}.json")); runs = d["runs"]
rows = []
for s in range(1, 9):
    al = [l for l in json.load(open(A % s))["lines"] if not l["is_tag"]]
    cov = {l["line"]: l["cov"] for l in runs[f"{pre}{s}"]["lines"] if l["be"] == "gigaam"}
    for i, l in enumerate(al): rows.append((s, i, l["coverage"], l["path_frames"], l["path_conf"], l["mean_peak"], l["start_s"], l["end_s"], cov[i]))
print(f"## {song}: ACE alignment per line (median over 8 seeds) vs GigaAM windowed coverage\n")
print("| line | ACE coverage | path frames | path conf | mean peak | ACE start-end (median) | ASR cov (GigaAM) |\n|---|---|---|---|---|---|---|")
for i in sorted({r[1] for r in rows}):
    r = [x for x in rows if x[1] == i]
    print(f"| {i+1} | {st.median(x[2] for x in r):.2f} | {st.median(x[3] for x in r):.0f} | {st.median(x[4] for x in r):.2f} | {st.median(x[5] for x in r):.2f} | {st.median(x[6] for x in r):.1f}-{st.median(x[7] for x in r):.1f} | {st.median(x[8] for x in r):.2f} |")
a = np.array(rows, float)
for j, nm in ((2, "ACE coverage"), (3, "path_frames"), (4, "path_conf"), (5, "mean_peak")):
    print(f"corr({nm}, ASR line coverage) over {len(a)} line-takes: {np.corrcoef(a[:,j], a[:,8])[0,1]:.2f}")
print("\nmean ASR coverage when path_frames < 20: %.2f (n=%d); >= 20: %.2f (n=%d)" % (a[a[:,3]<20][:,8].mean() if (a[:,3]<20).any() else float('nan'), (a[:,3]<20).sum(), a[a[:,3]>=20][:,8].mean(), (a[:,3]>=20).sum()))
