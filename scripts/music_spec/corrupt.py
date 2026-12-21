"""Controlled corruptions for calibrating the scorer (the YuE2 report's mismatched-control idea).

Each returns a new Spec; the matching score must drop (tests/music_spec/test_calibration.py).
"""
from __future__ import annotations

import random

from .spec import Note, Spec, parse_chord


def displace(spec: Spec, by: float = 0.5) -> Spec:
    """Shift every note and chord by `by` quarters: syllables leave their metric positions."""
    s = spec.copy()
    for n in s.notes:
        n.onset += by
    s.chords = [parse_chord(c.time + by, c.symbol) for c in s.chords]
    last = s.bars[-1]
    s.bars.append((last[0] + last[1], last[1], last[2]))
    return s


def perturb_pitches(spec: Spec, seed: int = 0, prob: float = 0.6) -> Spec:
    """Move notes 2–5 scale steps up or down: shape and chord fit should suffer."""
    rng = random.Random(seed)
    s = spec.copy()
    for n in s.notes:
        if rng.random() < prob:
            scale = sorted(s.key_at(n.onset).pcs)
            octave, pc = divmod(n.pitch, 12)
            idx = min(range(len(scale)), key=lambda i: abs(scale[i] - pc))
            step = rng.choice([-5, -4, -3, -2, 2, 3, 4, 5])
            j = idx + step
            n.pitch = (octave + j // len(scale)) * 12 + scale[j % len(scale)]
    return s


def rotate_chords(spec: Spec) -> Spec:
    """Keep chord times, rotate the symbols by one: harmony no longer fits the melody or cadences."""
    s = spec.copy()
    syms = [c.symbol for c in s.chords]
    syms = syms[1:] + syms[:1]
    s.chords = [parse_chord(c.time, sym) for c, sym in zip(s.chords, syms)]
    return s


def flatten_rhythm(spec: Spec) -> Spec:
    """Within each lyric line, give every note the same duration over the same span."""
    s = spec.copy()
    for _, ph in sorted(s.line_notes().items()):
        start, end = ph[0].onset, ph[-1].onset + ph[-1].dur
        d = (end - start) / len(ph)
        for i, n in enumerate(ph):
            n.onset, n.dur = start + i * d, d
    return s


def repeat_first_phrase(spec: Spec) -> Spec:
    """Replace every phrase with a literal copy of the first (the report's B–D–E–E flaw)."""
    s = spec.copy()
    phrases = [ph for _, ph in sorted(s.line_notes().items())]
    first = phrases[0]
    out: list[Note] = []
    for li, ph in enumerate(phrases):
        t0 = ph[0].onset
        for n in first:
            out.append(Note(t0 + n.onset - first[0].onset, n.pitch, n.dur, n.token, li))
    s.notes = out
    return s


def drop_syllable(spec: Spec, index: int = 3) -> Spec:
    """Gate check: a lost syllable must fail G1."""
    s = spec.copy()
    s.notes = s.notes[:index] + s.notes[index + 1:]
    return s


def transpose(spec: Spec, semitones: int = 12) -> Spec:
    """Gate check: an octave up must still pass G2 (one global transposition is allowed since
    d3e7971), reporting a negative transpose_to_range."""
    s = spec.copy()
    for n in s.notes:
        n.pitch += semitones
    return s
