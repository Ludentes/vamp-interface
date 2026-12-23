"""Why does dropouts.py say 'none' on takes with quiet fills? Per take: 50 ms RMS of the mix, relative to the take median
(dropouts.py's reference) and relative to the median of the sung windows: percentiles inside the fill windows, share of fill
frames more than 30 dB and 20 dB under the take median."""
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
S = Path("/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_phrase")
F = json.load(open(S / "results/fills.json"))
print("| arm | take median vs sung median dB | fill level vs sung median dB: p10 / p50 / p90 | fill frames >30 dB under take median | >20 dB under |\n|---|---|---|---|---|")
for arm in ("p60", "p76", "p90"):
    agg = []
    for s in range(1, 9):
        x, sr = sf.read(json.load(open(S / f"takes/{arm}_s{s}.json"))["audio"], always_2d=True); x = x.mean(1); h = int(.05 * sr); n = len(x) // h
        db = 20 * np.log10(np.sqrt((x[:n*h].reshape(n, h) ** 2).mean(1)) + 1e-9); med = np.median(db)
        g = json.load(open(S / f"guides/blues_{arm}_tr1_pexp60fixvib_acc-none.json")); beat = 60 / g["bpm"]
        L = {}
        for nn in json.load(open(S / f"builds/blues_{arm}_tr1_pexp60fixvib/logs/score.json"))["vocal"]:
            if nn["kind"] == "breath": continue
            a, b = nn["onset_q"] * beat - g["shift_s"], (nn["onset_q"] + nn["dur_q"]) * beat - g["shift_s"]
            w = L.setdefault(nn["line"], [a, b]); w[0] = min(w[0], a); w[1] = max(w[1], b)
        fill = [(w["win"][0], w["win"][1]) for w in F[f"{arm}_s{s}"]["lines"]]
        c = lambda ws: np.concatenate([db[int(a / .05):int(b / .05)] for a, b in ws])
        sm = np.median(c(list(L.values()))); f = c(fill)
        agg.append((med - sm, *np.percentile(f - sm, (10, 50, 90)), np.mean(f < med - 30), np.mean(f < med - 20)))
    m = np.median(np.array(agg), axis=0)
    print(f"| {arm} | {m[0]:.1f} | {m[1]:.0f} / {m[2]:.0f} / {m[3]:.0f} | {m[4]:.2f} | {m[5]:.2f} |")
