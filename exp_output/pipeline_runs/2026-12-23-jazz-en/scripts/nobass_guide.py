"""Scratch wrapper (spike_carve_bass, NOT a change to scripts/). MODE d1: carve range extended to 0 Hz (bass pulled under the voice).
MODE d2: piano stem replaced by the comping-only stem (no bass notes, same piano gain/scale as the full piano), default carving.
Usage: CB_MODE=d1|d2 python carve_bass_guide.py BUILD NAME OUT --acc texture   (repo root, PYTHONPATH=.)"""
import os, sys
import numpy as np, librosa
from pathlib import Path
from scripts.music_symbolic import guide as G
mode = "d2"; T = Path("exp_output/pipeline_runs/2026-12-23-jazz-en")
if mode == "d1":
    G.CARVE_RANGE_HZ = (0.0, 8000.0)
else:
    orig_bp = G.build_piano
    def bp(build, t_from, total):
        full = orig_bp(build, t_from, total); s_full = 0.89 / (np.max(np.abs(full)) + 1e-9)
        c, _ = librosa.load(next((T / "stems").glob(Path(sys.argv[1]).name + "_comp_piano.flac")), sr=G.SR, mono=True)
        c = c[int(round(t_from * G.SR)):][:total]; c = np.pad(c, (0, total - len(c)))
        c = c * s_full; MARK.append(c); print("acc scale", s_full, flush=True)   # keep the comping at its level inside the full piano
        return c
    MARK = []; orig_norm = G.norm
    G.norm = lambda x: x if any(x is m for m in MARK) else orig_norm(x)
    G.build_piano = bp
sys.argv = ["guide"] + sys.argv[1:]
G.main()
