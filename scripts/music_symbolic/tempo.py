"""Stage b (part 3): one shared tempo map for piano and voice.

Pianist Transformer picks its own global tempo (spike probe: a 66-bpm score comes back at ~125), so its map is
rescaled to the spec bpm. Its map changes on every distinct onset (every eighth here); the spike measured
56-80 bpm swings between neighbouring eighths, which is micro-timing, not phrase rubato. `shape` turns it into
phrase-level rubato, measured by `metrics`:

1. beat level: the model's time per beat (duration-preserving average of its per-onset map);
2. smoothing: a 5-beat triangular window in log-tempo (one bar plus a beat), so the curve follows the phrase;
3. a depth limit: deviations from the mean clamped to +-RUBATO_MAX;
4. phrase shape: a ritardando into each lyric line's last note (-LINE_RIT at the deepest), recovering at the
   next line, and a final ritardando over the last two bars down to -FINAL_RIT;
5. rescaled so the song up to the final ritardando lasts exactly as long as at the spec bpm.
"""
from __future__ import annotations

import numpy as np

RUBATO_MAX = 0.08
LINE_RIT = 0.07
FINAL_RIT = 0.30
SMOOTH_BEATS = 5


def q_to_sec_fn(tempos: list[tuple[float, float]]):
    """tempos: (quarter, bpm) sorted, first at 0. Returns f(q) -> seconds (vectorised over arrays too)."""
    qs = np.array([q for q, _ in tempos], float)
    bpms = np.array([b for _, b in tempos], float)
    acc = np.concatenate([[0.0], np.cumsum(np.diff(qs) * 60.0 / bpms[:-1])])

    def f(q):
        q = np.asarray(q, float)
        i = np.clip(np.searchsorted(qs, q, side="right") - 1, 0, len(qs) - 1)
        r = acc[i] + (q - qs[i]) * 60.0 / bpms[i]
        return float(r) if r.ndim == 0 else r
    return f


def rescale(tempos, end_q: float, bpm: float):
    """Multiply every tempo by one factor so that [0, end_q] lasts end_q quarters at `bpm`."""
    f = q_to_sec_fn(tempos)
    factor = f(end_q) / (end_q * 60.0 / bpm)
    return [(q, b * factor) for q, b in tempos], factor


def beat_tempi(tempos, end_q: float, beat: float = 1.0) -> np.ndarray:
    """Tempo per beat: the beat's length under the map, as bpm (duration-preserving)."""
    f = q_to_sec_fn(tempos)
    edges = np.arange(0.0, end_q + 1e-9, beat)
    return 60.0 * beat / np.diff(f(edges))


def smooth_log(x: np.ndarray, width: int = SMOOTH_BEATS) -> np.ndarray:
    if width <= 1:
        return x.copy()
    half = width // 2
    w = np.array([half + 1 - abs(k) for k in range(-half, half + 1)], float)
    lx = np.log(x)
    pad = np.pad(lx, half, mode="edge")
    return np.exp(np.convolve(pad, w / w.sum(), mode="valid"))


def phrase_envelope(n_beats: int, line_ends_q: list[float], end_q: float, final_from_q: float,
                    beat: float = 1.0, line_rit: float = LINE_RIT, final_rit: float = FINAL_RIT) -> np.ndarray:
    """Multiplier per beat: ritardando over the two beats before each line end, final ritardando to the end."""
    env = np.ones(n_beats)
    centres = (np.arange(n_beats) + 0.5) * beat
    for e in line_ends_q:
        for k, c in enumerate(centres):
            d = e - c
            if 0 < d <= 2.0 * beat:   # the two beats leading into the line end
                depth = min(1.0, 1.0 - (d - 0.5 * beat) / (2.0 * beat))  # off-grid line ends: cap at LINE_RIT
                env[k] *= 1.0 - line_rit * depth
    for k, c in enumerate(centres):
        if c >= final_from_q:
            env[k] *= 1.0 - final_rit * (c - final_from_q) / max(end_q - final_from_q, 1e-9)
    return env


def shape(raw_tempos, end_q: float, bpm: float, line_ends_q: list[float], final_from_q: float,
          beat: float = 1.0, smooth: int = SMOOTH_BEATS, rubato_max: float = RUBATO_MAX,
          line_rit: float = LINE_RIT, final_rit: float = FINAL_RIT) -> list[tuple[float, float]]:
    bt = beat_tempi(raw_tempos, end_q, beat)
    sm = smooth_log(bt, smooth)
    mean = np.exp(np.mean(np.log(sm)))
    sm = np.clip(sm, mean * (1 - rubato_max), mean * (1 + rubato_max))
    env = phrase_envelope(len(sm), line_ends_q, end_q, final_from_q, beat, line_rit, final_rit)
    t = sm * env
    tempos = [(k * beat, float(x)) for k, x in enumerate(t)]
    # rescale so the part before the final ritardando keeps the spec duration
    f = q_to_sec_fn(tempos)
    factor = f(final_from_q) / (final_from_q * 60.0 / bpm)
    return [(q, b * factor) for q, b in tempos]


def per_beat(raw_tempos, end_q: float, bpm: float, beat: float = 1.0):
    bt = beat_tempi(raw_tempos, end_q, beat)
    return rescale([(k * beat, float(x)) for k, x in enumerate(bt)], end_q, bpm)[0]


def metrics(tempos, end_q: float, bpm: float, line_ends_q: list[float], grid: float = 0.5,
            final_from_q: float | None = None) -> dict:
    """Rubato range, neighbour jitter (on a fixed grid, so maps of any granularity compare) and phrase-end
    ritardando (tempo in the beat before each line end, relative to the song's median)."""
    f = q_to_sec_fn(tempos)
    edges = np.arange(0.0, end_q + 1e-9, grid)
    g = 60.0 * grid / np.diff(f(edges))
    jit = np.abs(np.diff(np.log(g))) * 100
    med = float(np.median(g))
    rit = [60.0 / (f(e) - f(e - 1.0)) / med - 1 for e in line_ends_q if e >= 1.0]
    body = g[: int(round(final_from_q / grid))] if final_from_q else g
    return {"body_bpm_min": round(float(body.min()), 1), "body_bpm_max": round(float(body.max()), 1),
            "body_range_pct": round(float((body.max() - body.min()) / med * 100), 1),
            "bpm_min": round(float(g.min()), 1), "bpm_max": round(float(g.max()), 1), "bpm_median": round(med, 1),
            "range_pct": round(float((g.max() - g.min()) / med * 100), 1),
            "neighbour_jitter_pct_median": round(float(np.median(jit)), 2),
            "neighbour_jitter_pct_p95": round(float(np.percentile(jit, 95)), 2),
            "line_end_tempo_vs_median_pct": round(float(np.mean(rit) * 100), 1) if rit else None,
            "duration_s": round(f(end_q), 2), "flat_duration_s": round(end_q * 60.0 / bpm, 2)}
