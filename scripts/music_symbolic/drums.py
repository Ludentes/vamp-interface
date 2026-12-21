"""A numpy drum machine for guide accompaniments: a sine-sweep kick and a noise-burst clap.

No sample kit is installed and a guide does not need a good one (design
docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Guide accompaniment*). Deterministic: the clap's
noise comes from a fixed seed.
"""
from __future__ import annotations

import numpy as np

KICK_S = 0.30      # kick length; at 130 bpm a beat is 0.46 s, so kicks never overlap
CLAP_S = 0.18


def kick(sr: int) -> np.ndarray:
    """Sine sweep 150 -> 45 Hz with an exponential pitch and amplitude decay, and a short click."""
    n = int(KICK_S * sr)
    t = np.arange(n) / sr
    f = 45 + 105 * np.exp(-t / 0.035)
    phase = 2 * np.pi * np.cumsum(f) / sr
    y = np.sin(phase) * np.exp(-t / 0.09)
    y[: int(0.002 * sr)] += np.linspace(0.4, 0, int(0.002 * sr))
    return y * 0.9


def clap(sr: int, seed: int = 7) -> np.ndarray:
    """Three noise bursts 10 ms apart, then a decaying tail; band-limited by a first difference and a short smoother
    (roughly 1-5 kHz), no filter library needed."""
    rng = np.random.default_rng(seed)
    n = int(CLAP_S * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)
    k = max(1, int(sr / 6000))
    noise = np.convolve(noise, np.ones(k) / k, mode="same")
    env = np.exp(-t / 0.045)
    for d in (0.0, 0.010, 0.020):
        i = int(d * sr)
        env[i:i + int(0.004 * sr)] = np.maximum(env[i:i + int(0.004 * sr)], 1.0)
    return 0.35 * noise * env


def render(hits, q_to_s, sr: int, total: int, t0: float = 0.0) -> np.ndarray:
    """Mono drum stem of `total` samples: each (onset in quarters, kind) placed at q_to_s(onset) - t0 seconds."""
    y = np.zeros(total)
    parts = {"kick": kick(sr), "clap": clap(sr)}
    for q, kind in hits:
        i0 = int(round((q_to_s(q) - t0) * sr))
        if i0 < 0 or i0 >= total:
            continue
        x = parts[kind][: total - i0]
        y[i0:i0 + len(x)] += x
    return y


def onset_count(y: np.ndarray, sr: int, rel: float = 0.1, smooth_s: float = 0.025, gap_s: float = 0.1) -> int:
    """Onsets in a drum stem: the amplitude envelope (|y| smoothed over `smooth_s`, which spans a 45 Hz kick cycle)
    rising above `rel` x its peak, at least `gap_s` after the previous onset. Simultaneous hits (kick and clap on
    2 and 4) count once."""
    k = max(1, int(smooth_s * sr))
    env = np.convolve(np.abs(y), np.ones(k) / k, mode="same")
    above = env > rel * env.max()
    rises = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if above[0]:
        rises = np.concatenate([[0], rises])
    count, last = 0, -np.inf
    for r in rises:
        if r - last >= gap_s * sr:
            count += 1
        last = r
    return count
