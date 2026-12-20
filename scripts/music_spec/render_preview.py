"""Render a song-spec draft to a plain preview WAV: the melody and quiet block triads in the third octave.
For listening to the notes, not for judging sound.

The melody is sung by default: each lyric line is one continuous voice-like tone ("ah" vowel) that
glides between notes, holds every note for its full written length, adds a slight vibrato on held notes
and breathes only at rests and line ends, so a phrase is heard as a phrase. `--plucked` gives the old
preview (every note a separate decaying tone), which made short notes sound like clipped words
(Kirill's blind listening, 2026-12-20).

Usage: python -m scripts.music_spec.render_preview DRAFT.abc [...] --out DIR [--transpose N] [--plucked]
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


FORMANTS = ((700.0, 1.0, 130.0), (1150.0, 0.5, 150.0), (2800.0, 0.2, 250.0))  # an "ah" vowel


def vowel_gain(f: np.ndarray) -> np.ndarray:
    return 0.08 + sum(a * np.exp(-0.5 * ((f - fc) / bw) ** 2) for fc, a, bw in FORMANTS)


def sung_segment(pitch: np.ndarray, onset_mask: np.ndarray, amp: float) -> np.ndarray:
    """One breath: `pitch` is the written MIDI pitch per sample, `onset_mask` marks note starts."""
    n = len(pitch)
    t = np.arange(n) / SR
    glide = np.empty(n)  # portamento: a one-pole slide of about 40 ms between notes
    a = np.exp(-1.0 / (0.04 * SR))
    acc = pitch[0]
    for i in range(n):
        acc = a * acc + (1 - a) * pitch[i]
        glide[i] = acc
    since = np.zeros(n)  # time since the last note start, for vibrato that grows on held notes
    last = 0
    for i in range(n):
        if onset_mask[i]:
            last = i
        since[i] = (i - last) / SR
    vib = 0.25 * np.clip((since - 0.2) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.5 * t)
    f0 = 440.0 * 2 ** ((glide + vib - 69) / 12)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for k in range(1, 16):
        fk = f0 * k
        y += (fk < SR / 2 - 1000) * vowel_gain(fk) / k * np.sin(k * phase)
    env = np.ones(n)
    att, rel = min(n, int(0.04 * SR)), min(n, int(0.12 * SR))
    env[:att] = np.linspace(0, 1, att)
    env[n - rel:] *= np.linspace(1, 0, rel)
    dip = np.zeros(n)  # a small dip at each new syllable, so repeated pitches are still heard as notes
    for i in np.flatnonzero(onset_mask[1:]) + 1:
        w = min(int(0.03 * SR), n - i)
        dip[i:i + w] = np.maximum(dip[i:i + w], 0.35 * np.hanning(2 * w)[w:] if w else 0)
    return amp * env * (1 - dip) * y / (np.abs(y).max() or 1.0)


def sing(spec, out: np.ndarray, transpose: int, amp: float) -> None:
    """Add the melody, one breath per lyric line, split again wherever the score has a rest."""
    notes = sorted(spec.notes, key=lambda n: n.onset)
    groups, cur = [], []
    for n in notes:
        if cur and (n.line != cur[-1].line or n.onset > cur[-1].onset + cur[-1].dur + 1e-6):
            groups.append(cur)
            cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    for g in groups:
        s0 = int(spec.seconds(g[0].onset) * SR)
        s1 = int(spec.seconds(g[-1].onset + g[-1].dur) * SR)
        if s1 - s0 < 2:
            continue
        pitch = np.full(s1 - s0, float(g[0].pitch + transpose))
        mask = np.zeros(s1 - s0, bool)
        for n in g:  # each note from its start to the end of the breath; later notes overwrite: no gaps
            a = int(spec.seconds(n.onset) * SR) - s0
            pitch[a:] = n.pitch + transpose
            mask[min(a, len(mask) - 1)] = True
        y = sung_segment(pitch, mask, amp)
        out[s0:s0 + len(y)] += y[: len(out) - s0]


def render(spec, transpose: int = 0, sung: bool = True) -> np.ndarray:
    end = spec.bars[-1][0] + spec.bars[-1][1] if spec.bars else 0.0
    end = max([end] + [n.onset + n.dur for n in spec.notes])
    out = np.zeros(int(spec.seconds(end) * SR) + SR)

    def add(start_q: float, dur_q: float, pitch: float, amp: float):
        s = int(spec.seconds(start_q) * SR)
        y = tone(midi_hz(pitch), spec.seconds(dur_q), amp)
        out[s:s + len(y)] += y[: len(out) - s]

    if sung:
        sing(spec, out, transpose, 0.3)
    else:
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
    ap.add_argument("--plucked", action="store_true", help="the old preview: each note a separate decaying tone")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for d in a.drafts:
        spec = load_draft(d)
        y = render(spec, a.transpose, sung=not a.plucked)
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
