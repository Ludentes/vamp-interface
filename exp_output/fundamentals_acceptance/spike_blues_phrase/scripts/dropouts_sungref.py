"""dropouts.py with one change: the reference is the median level of the SUNG windows, not of the whole take (in the phrase
arms most of the take is fill/intro/outro, so the take median is itself about 30 dB under the voice). Same 50 ms frames,
>= 150 ms, 30 dB under, first and last 2 s ignored. Run with .venv-music/bin/python -I."""
import json, numpy as np, soundfile as sf, statistics as st
from pathlib import Path
F = Path("/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance"); S = F / "spike_blues_phrase"; T = F / "spike_blues_tempo"
ARMS = {"t90l": (T, "blues_t90"), "p60": (S, "blues_p60"), "p76": (S, "blues_p76"), "p90": (S, "blues_p90")}
def drops(path, sung):
    x, sr = sf.read(path, always_2d=True); x = x.mean(1); h = int(.05 * sr); n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[:n*h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    ref = np.median(np.concatenate([db[int(a / .05):int(b / .05)] for a, b in sung])); low = db < ref - 30
    out = []; i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]: j += 1
            if (j - i) * .05 >= .15 and i * .05 > 2 and j * .05 < n * .05 - 2: out.append((i * .05, j * .05))
            i = j
        else: i += 1
    return out
print("| arm | takes with a silent stretch | total silent s (8 takes) | median silent s per take | stretches per take (median) | guide silent s |\n|---|---|---|---|---|---|")
detail = {}
for arm, (base, name) in ARMS.items():
    g0 = json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none.json")); beat = 60 / g0["bpm"]
    L = {}
    for nn in json.load(open(base / f"builds/{name}_tr1_pexp60fixvib/logs/score.json"))["vocal"]:
        if nn["kind"] == "breath": continue
        a, b = nn["onset_q"] * beat - g0["shift_s"], (nn["onset_q"] + nn["dur_q"]) * beat - g0["shift_s"]
        w = L.setdefault(nn["line"], [a, b]); w[0] = min(w[0], a); w[1] = max(w[1], b)
    sung = list(L.values())
    d = [drops(json.load(open(S / f"takes/{arm}_s{s}.json"))["audio"], sung) for s in range(1, 9)]
    g = drops(json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none_full.json"))["audio"], sung)
    tot = [sum(b - a for a, b in x) for x in d]
    print(f"| {arm} | {sum(bool(x) for x in d)} / 8 | {sum(tot):.1f} | {st.median(tot):.1f} | {st.median(len(x) for x in d):.1f} | {sum(b - a for a, b in g):.1f} |")
    detail[arm] = {"takes": d, "guide": g}
json.dump(detail, open(S / "results/dropouts_sungref.json", "w"))
