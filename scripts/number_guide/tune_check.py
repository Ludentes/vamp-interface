"""Is the tune kept when something is switched off? Share of sung notes at the right pitch (within half a semitone), against the same notes in shuffled order, and
pitch agreement between takes. CPU, 6 processes. Run through scripts/music_eval/uvrun.sh python scripts/number_guide/tune_check.py LAB_DIR ARM ARM"""
import json, statistics as st, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from scripts.music_eval import pitch as P                 # noqa: E402
from scripts.music_eval.evaluate import SR                # noqa: E402
H, arms = Path(sys.argv[1]).resolve(), sys.argv[2:]
def f0(j):
    d = json.loads((H / f"results/harness/{j[0]}_s{j[1]}.json").read_text()); z = np.load(R / f"exp_output/music_eval/cache/sep/{d['sha256']}.npz")["vocal"]; z = z if z.ndim == 1 else z.mean(0 if z.shape[0] < 9 else 1)
    return P.mask_to_segments(P.f0_track(z, SR)[0], d["vocal_segments"]), d["dims"]["melody"].get("global_offset_s") or 0.0
def hits(f, notes, off):
    m = 69 + 12 * np.log2(f / 440); h = []
    for a, b, p in notes: x = m[max(0, int((a + off) / .01)):max(0, int((b + off) / .01))]; x = x[~np.isnan(x)]; h.append(abs(np.median(x) - p) < .5) if len(x) > 3 else None
    return float(np.mean(h)), len(h) / len(notes)
def agree(x, y): n = min(len(x), len(y)); x, y = x[:n], y[:n]; b = ~np.isnan(x) & ~np.isnan(y); return float(np.mean(np.abs(12 * np.log2(x[b] / y[b])) < .5))
if __name__ == "__main__":
    J = [(a, s) for a in arms for s in range(1, 9)]
    with Pool(6) as p: F = dict(zip(J, p.map(f0, J, chunksize=1)))
    N = P.read_midi_notes(json.loads((H / f"takes/{arms[0]}_s1.json").read_text())["score_midi"]); g = np.random.default_rng(0); W = [[(a, b, int(q)) for (a, b, _), q in zip(N, g.permutation([p for *_, p in N]))] for _ in range(20)]; o = {}
    for a in arms:
        r = [hits(F[a, s][0], N, F[a, s][1]) for s in range(1, 9)]
        o[a] = {"notes_right": round(st.median(x for x, _ in r), 3), "range": [round(min(r)[0], 3), round(max(r)[0], 3)], "notes_with_a_pitch": round(st.median(y for _, y in r), 3), "same_notes_shuffled": round(st.mean(hits(F[a, s][0], w, F[a, s][1])[0] for s in range(1, 9) for w in W), 3)}
    b = arms[0]
    for a in arms[1:]: o[f"pitch agreement {b}~{a}, same seed"] = round(st.median(agree(F[b, s][0], F[a, s][0]) for s in range(1, 9)), 3)
    o[f"pitch agreement {b}~{b}, other seeds"] = round(st.median(agree(F[b, s][0], F[b, t][0]) for s in range(1, 9) for t in range(s + 1, 9)), 3); (H / "results/tune.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
