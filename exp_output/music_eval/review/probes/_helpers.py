"""Shared helpers for the review probes (copies of tests/music_eval helpers; no harness edits)."""
import numpy as np
from scripts.music_eval import pitch as P

SR = 44100
NOTES = [(1 + 0.5 * i, 1.45 + 0.5 * i, p) for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 64, 60] * 3)]


def f0_from_notes(notes, dur, shift=0.0):
    c = P.score_contour(notes, int(dur / P.HOP_S), P.HOP_S) + shift
    return 440 * 2 ** ((c - 69) / 12)


def tone(f0, dur, sr=SR, harm=8, noise=0.0, seed=0):
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, harm + 1) if f0 * k < sr / 2)
    rng = np.random.default_rng(seed)
    return (0.2 * y / np.max(np.abs(y)) + noise * rng.standard_normal(len(t))).astype(np.float32)
