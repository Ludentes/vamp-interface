"""A numpy drum machine for guide accompaniments: a sine-sweep kick, a noise-burst clap, and (composer-fundamentals
performance layer) a snare, a closed hi-hat and a ride cymbal, all synthetic.

No sample kit is installed and a guide does not need a good one (design
docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Guide accompaniment*). Deterministic: the clap's
noise comes from a fixed seed. Synthetic snare, hat and ride rather than samples: the design's call (*Patterns*, Kits:
"the guide's accompaniment is synthetic already").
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


SNARE_S = 0.20
HAT_S = 0.07
RIDE_S = 0.9


def _bright_noise(rng, n: int, diffs: int) -> np.ndarray:
    x = rng.standard_normal(n)
    for _ in range(diffs):                 # each first difference tilts the spectrum up 6 dB/octave
        x = np.diff(x, prepend=0.0)
    return x / (np.max(np.abs(x)) + 1e-12)


def snare(sr: int, seed: int = 11) -> np.ndarray:
    """A 185 Hz body (sine, fast decay) under a bright noise burst (the wires)."""
    n = int(SNARE_S * sr)
    t = np.arange(n) / sr
    body = np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.03)
    wires = _bright_noise(np.random.default_rng(seed), n, 1) * np.exp(-t / 0.055)
    return 0.35 * body + 0.45 * wires


def hat(sr: int, seed: int = 13) -> np.ndarray:
    """A closed hi-hat: twice-differenced noise (mostly above 5 kHz) with a 12 ms decay."""
    n = int(HAT_S * sr)
    t = np.arange(n) / sr
    return 0.3 * _bright_noise(np.random.default_rng(seed), n, 2) * np.exp(-t / 0.012)


RIDE_PARTIALS = (3150.0, 4410.0, 5370.0, 6830.0, 8120.0)   # inharmonic, a metallic ping


def ride(sr: int, seed: int = 17) -> np.ndarray:
    """A ride cymbal: five inharmonic partials ringing ~0.35 s, a short bright noise attack."""
    n = int(RIDE_S * sr)
    t = np.arange(n) / sr
    ping = sum(np.sin(2 * np.pi * f * t + k) for k, f in enumerate(RIDE_PARTIALS)) / len(RIDE_PARTIALS)
    attack = _bright_noise(np.random.default_rng(seed), n, 2) * np.exp(-t / 0.02)
    return 0.22 * ping * np.exp(-t / 0.35) + 0.12 * attack


VOICES = {"kick": kick, "clap": clap, "snare": snare, "hat": hat, "ride": ride}


def render(hits, q_to_s, sr: int, total: int, t0: float = 0.0) -> np.ndarray:
    """Mono drum stem of `total` samples: each (onset in quarters, kind) or (onset, kind, velocity) placed at
    q_to_s(onset) - t0 seconds, its amplitude scaled by velocity / 100 (two-field hits: as before, unscaled)."""
    y = np.zeros(total)
    parts: dict = {}
    for h in hits:
        q, kind, *rest = h
        if kind not in parts:
            parts[kind] = VOICES[kind](sr)
        i0 = int(round((q_to_s(q) - t0) * sr))
        if i0 < 0 or i0 >= total:
            continue
        x = parts[kind][: total - i0]
        if rest and rest[0] != 100:
            x = x * (rest[0] / 100.0)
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
