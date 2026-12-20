"""Render a song-spec draft to a plain preview WAV: melody as a soft additive tone, chords as
quiet block triads in the third octave. For listening to the notes, not for judging sound.

Usage: python -m scripts.music_spec.render_preview DRAFT.abc [...] --out DIR [--transpose N]
"""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

from .spec import load_draft

SR = 44100


def tone(freq: float, seconds: float, amp: float, partials=(1.0, 0.35, 0.15, 0.06)) -> np.ndarray:
    n = max(1, int(seconds * SR))
    t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(partials))
    attack, release = min(n, int(0.02 * SR)), min(n, int(0.08 * SR))
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    env[n - release:] *= np.linspace(1, 0, release)
    env *= np.exp(-t * 0.8)  # piano-like decay
    return amp * env * y


def midi_hz(p: float) -> float:
    return 440.0 * 2 ** ((p - 69) / 12)


def render(spec, transpose: int = 0) -> np.ndarray:
    end = max((n.onset + n.dur for n in spec.notes), default=0.0)
    if spec.chords:
        end = max(end, spec.chords[-1].time + 1)
    out = np.zeros(int(spec.seconds(end) * SR) + SR)

    def add(start_q: float, dur_q: float, pitch: float, amp: float):
        s = int(spec.seconds(start_q) * SR)
        y = tone(midi_hz(pitch), spec.seconds(dur_q), amp)
        out[s:s + len(y)] += y[: len(out) - s]

    for n in spec.notes:
        add(n.onset, n.dur, n.pitch + transpose, 0.25)
    for i, c in enumerate(spec.chords):
        nxt = spec.chords[i + 1].time if i + 1 < len(spec.chords) else end
        for pc in sorted(c.pcs):
            add(c.time, nxt - c.time, 48 + (pc + transpose) % 12, 0.05)  # close voicing, C3 octave
        add(c.time, nxt - c.time, 36 + (c.bass + transpose) % 12, 0.07)
    peak = np.abs(out).max() or 1.0
    return out / peak * 0.8


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--transpose", type=int, default=0)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for d in a.drafts:
        spec = load_draft(d)
        y = render(spec, a.transpose)
        path = Path(a.out) / f"{Path(d).parent.name}_{Path(d).stem}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((y * 32767).astype("<i2").tobytes())
        print(path, f"{len(y) / SR:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
