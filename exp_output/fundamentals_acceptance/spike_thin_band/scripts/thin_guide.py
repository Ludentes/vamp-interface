"""Scratch wrapper (spike_thin_band, NOT a change to scripts/): scripts.music_symbolic.guide --acc texture with the band
thinned. THIN_MODE: b1 = bass-only piano stem (at its level inside the full piano) + kit; b2 = kit only; b3 = full band
12 dB quieter vs the vocal (piano and kit). The guide's own norm() peak-normalises the accompaniment, so it is replaced
for that one array by a fixed scale = the full piano's scale (0.89/peak) times the mode's gain.
Usage: THIN_MODE=b1 python thin_guide.py BUILD NAME OUT --acc texture   (repo root, PYTHONPATH=.)"""
import os, sys
import numpy as np, soundfile as sf, librosa
from pathlib import Path
from scripts.music_symbolic import guide as G
mode = os.environ["THIN_MODE"]; T = Path("exp_output/fundamentals_acceptance/spike_thin_band")
orig_bp, orig_norm, orig_dr = G.build_piano, G.norm, G.electro_drums
MARK = []
def bp(build, t_from, total):
    full = orig_bp(build, t_from, total)
    s_full = 0.89 / (np.max(np.abs(full)) + 1e-9)
    if mode == "b1":
        b, _ = librosa.load(T / "stems/bass_piano.flac", sr=G.SR, mono=True)
        b = b[int(round(t_from * G.SR)):][:total]; acc = np.pad(b, (0, total - len(b))) * s_full
    elif mode == "b2":
        acc = np.zeros(total)
    elif mode == "b3":
        acc = full * s_full * 10 ** (-12 / 20)
    else:
        raise SystemExit(mode)
    MARK.append(acc); print("acc scale", s_full, "mode", mode, flush=True)
    return acc
def norm(x):
    return x if any(x is m for m in MARK) else orig_norm(x)
def dr(*a, **k):
    d = orig_dr(*a, **k)
    return d * 10 ** (-12 / 20) if mode == "b3" else d
G.build_piano, G.norm, G.electro_drums = bp, norm, dr
sys.argv = ["guide"] + sys.argv[1:]
G.main()
