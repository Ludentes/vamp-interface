"""Do the steady tones of our synthetic cymbal survive into the covers?  Height of each line over its neighbourhood, long-term spectrum, 5-60 s; control = the same distance away from every line.
  .venv-music/bin/python scripts/number_guide/cymbal_tones.py OUT.json"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import welch
P = Path("exp_output/pipeline_runs"); N = Path("exp_output/number_guide")
def spec(p): y, sr = sf.read(p); y = y.mean(1) if y.ndim > 1 else y; f, S = welch(y[5 * sr:60 * sr], sr, nperseg=16384); return f, 10 * np.log10(S + 1e-15)
def height(a, fs): f, S = a; return [round(float(S[abs(f - x) < 12].max() - np.median(S[(abs(f - x) > 40) & (abs(f - x) < 250)])), 1) for x in fs]
if __name__ == "__main__":
    G = {"jazz": json.load(open(P / "2026-12-23-jazz/guides/jazz_ru_v6_chiA_d_acc-texture.json"))["audio"]}; f, S = spec(G["jazz"]); m = [(float(S[i] - np.median(S[max(0, i - 80):i + 80])), float(f[i])) for i in range(len(f)) if 2500 < f[i] < 14000]; L = []
    for h, x in sorted(m, reverse=True):
        if all(abs(x - y) > 150 for y in L): L.append(x)
        if len(L) == 8: break
    L = sorted(L); C = [x + 170 for x in L]; sets = {**{f"jazz_{a}": [N / f"rounding/jazz/audio/{a}_s{s}.flac" for s in range(1, 9)] for a in ("base", "authors")}, "english_base": [N / f"rounding/en/audio/base_s{s}.flac" for s in range(1, 9)], "blues_base": [N / f"rounding/blues/audio/base_s{s}.flac" for s in range(1, 9)]}; J = {"lines_hz": [round(x) for x in L], "guide_height_db": height((f, S), L), "guide_control": height((f, S), C)}
    with ProcessPoolExecutor(6) as ex:
        for k, v in sets.items(): A = list(ex.map(spec, v)); J[k] = {"lines": np.median([height(a, L) for a in A], 0).round(1).tolist(), "control": np.median([height(a, C) for a in A], 0).round(1).tolist()}
    json.dump(J, open(sys.argv[1], "w"), indent=1); print(json.dumps(J))
