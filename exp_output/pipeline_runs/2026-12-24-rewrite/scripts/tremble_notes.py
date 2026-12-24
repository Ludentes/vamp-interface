"""Where do takes B and C shake more than A? Per held note, pitch (cents) and loudness (dB) shake at 3-20 Hz, seed 2. Repo root, PYTHONPATH=."""
import json, sys
import numpy as np
from scripts.music_eval import audio as A, pitch as P
N = "exp_output/pipeline_runs/2026-12-24-rewrite/"; T = {"A": "en_v3b_s2", "B": "en_v3b_soft_s2", "C": "en_v3b_awata_s2"}
sc = json.load(open(N + "takes/en_v3b_s2.json"))["score_midi"]; notes = [n for n in P.read_midi_notes(sc) if n[1] - n[0] >= .4]
def shake(x):
    t = np.linspace(-1, 1, len(x)); d = x - np.polyval(np.polyfit(t, x, 2), t); w = np.hanning(len(d)); F = np.abs(np.fft.rfft(d * w)) ** 2
    f = np.fft.rfftfreq(len(d), .01); b = (f >= 3) & (f < 20); return np.sqrt(2 * F[b].sum() / len(d) / (w ** 2).sum()), f[b][F[b].argmax()]
R = {}
for k, t in T.items():
    v = A.separate(f"{N}audio/cover/{t}_00001.flac")[0]; f0, _ = P.f0_track(v, A.SR); db = A.frame_db(v, win_s=.025)
    for q, (s, e, _m) in enumerate(notes):
        i, j = int((s + .08) / .01), int((e - .06) / .01); c = f0[i:j]; ok = ~np.isnan(c)
        if len(c) >= 25 and ok.mean() >= .9:
            c = 1200 * np.log2(np.interp(np.arange(len(c)), np.flatnonzero(ok), c[ok])); R[k, q] = (*shake(np.clip(c, np.median(c) - 150, np.median(c) + 150)), *shake(db[i:j]))
q_all = [q for q in range(len(notes)) if all((k, q) in R for k in T)]; print(len(q_all), "notes read in all three")
for m, name in ((0, "pitch, cents"), (2, "loudness, dB")):
    X = {k: np.array([R[k, q][m] for q in q_all]) for k in T}
    print(f"\n{name}: " + "; ".join(f"{k} median {np.median(x):.2f}, 90th percentile {np.percentile(x, 90):.2f}, max {x.max():.2f}" for k, x in X.items()))
    for k in "BC": print(f"  {k} over A: notes {int((X[k] > X['A']).sum())} of {len(q_all)}, median difference {np.median(X[k] - X['A']):+.2f}")
    d = np.minimum(X["B"], X["C"]) - X["A"]
    for i in np.argsort(-d)[:6]: q = q_all[i]; print(f"  {notes[q][0]:5.1f} s ({notes[q][1]-notes[q][0]:.2f} s): " + ", ".join(f"{k} {R[k, q][m]:.1f} at {R[k, q][m + 1]:.0f} Hz" for k in T))
