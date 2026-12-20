"""A drafted song spec: native YuE2 ABC (melody + chord symbols) plus a lyric sidecar.

Sidecar `<draft>.lyrics.json`:
    {"lyrics": "data/song_spec/lyrics/umka.ru.txt",
     "lines": ["В тём ных за лах ...", ...]}
One string per lyric line; whitespace-separated tokens, one per sounding vocal note
(ties merged): a syllable, or "_" for a melisma continuation. Lines are consecutive.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

from . import abc_native
from .lyrics import Lyrics, load_lyrics, norm

REPO = Path(__file__).resolve().parents[2]

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY_INTERVALS = {
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "7sus4": (0, 5, 7, 10), "m(maj7)": (0, 3, 7, 11),
}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10, 11)  # natural minor plus the raised leading tone


def pitch_class(name: str) -> int:
    pc = NOTE_PC[name[0]]
    for ch in name[1:]:
        pc += 1 if ch == "#" else -1 if ch == "b" else 0
    return pc % 12


@dataclass(frozen=True)
class Chord:
    time: float
    symbol: str
    root: int
    quality: str
    pcs: frozenset
    bass: int

    @property
    def triad(self) -> str:
        """Root + triad quality, the YuE2 D.1 chord label (extensions and inversions dropped)."""
        q = self.quality
        tq = ("m" if q.startswith("m") and not q.startswith("maj") and q not in ("m7b5",) else
              "dim" if q in ("dim", "dim7", "m7b5") else "aug" if q == "aug" else
              "sus" if q.startswith("sus") or q == "7sus4" else "")
        return f"{self.root}{tq}"


def parse_chord(time: float, symbol: str) -> Chord:
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)(.*?)(?:/([A-G](?:bb|##|b|#)?))?", symbol)
    root = pitch_class(m.group(1))
    quality = m.group(2)
    pcs = frozenset((root + i) % 12 for i in QUALITY_INTERVALS[quality])
    bass = pitch_class(m.group(3)) if m.group(3) else root
    return Chord(time, symbol, root, quality, pcs, bass)


@dataclass
class Note:
    onset: float      # quarter notes from the start
    pitch: int        # MIDI
    dur: float        # quarter notes
    token: str = ""   # syllable, "_" for melisma, "" if unaligned
    line: int = -1    # lyric line index


@dataclass
class Spec:
    name: str
    bpm: int
    key: str                        # e.g. "F", "Dm"
    bars: list[tuple[float, float, tuple[int, int]]]  # (start, length in quarters, meter)
    notes: list[Note]
    chords: list[Chord]
    sections: list[tuple[float, str]] = field(default_factory=list)  # (start, label) from "% label"
    lyrics: Lyrics | None = None
    abc_text: str = ""

    @property
    def tonic(self) -> int:
        return pitch_class(self.key.rstrip("m"))

    @property
    def minor(self) -> bool:
        return self.key.endswith("m")

    @property
    def scale(self) -> set[int]:
        return {(self.tonic + i) % 12 for i in (MINOR if self.minor else MAJOR)}

    def seconds(self, quarters: float) -> float:
        return quarters * 60.0 / self.bpm

    def bar_at(self, t: float):
        for b in self.bars:
            if b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9:  # half-open: a barline belongs to the next bar
                return b
        return self.bars[-1]

    def chord_at(self, t: float) -> Chord | None:
        active = None
        for c in self.chords:
            if c.time <= t + 1e-9:
                active = c
            else:
                break
        return active

    def beat_length(self, meter: tuple[int, int]) -> float:
        n, d = meter
        if d == 8 and n % 3 == 0 and n > 3:
            return 1.5
        if d == 8:  # 3/8: one beat per bar; 2/8, 4/8, 5/8, 7/8: eighth-note beats
            return 1.5 if n == 3 else 0.5
        return 4.0 / d

    def metric_weight(self, t: float) -> float:
        """GTTM-style weight: downbeat 1, mid-bar strong beat 0.75, beat 0.5, half beat 0.25, else 0.125."""
        start, length, meter = self.bar_at(t)
        pos = round(t - start, 6)
        beat = self.beat_length(meter)
        nbeats = round(length / beat)
        if abs(pos) < 1e-6:
            return 1.0
        if nbeats % 2 == 0 and nbeats >= 4 and abs(pos - length / 2) < 1e-6:
            return 0.75
        if abs(pos / beat - round(pos / beat)) < 1e-6:
            return 0.5
        sub = beat / (3 if beat == 1.5 else 2)
        if abs(pos / sub - round(pos / sub)) < 1e-6:
            return 0.25
        return 0.125

    def line_notes(self) -> dict[int, list[Note]]:
        out: dict[int, list[Note]] = {}
        for n in self.notes:
            if n.line >= 0:
                out.setdefault(n.line, []).append(n)
        return out

    def section_of(self, t: float) -> str:
        label = self.sections[0][1] if self.sections else ""
        for start, name in self.sections:
            if start <= t + 1e-9:
                label = name
        return label

    def copy(self, **kw) -> "Spec":
        notes = [replace(n) for n in self.notes]
        return replace(self, notes=notes, chords=list(self.chords), bars=list(self.bars),
                       sections=list(self.sections), **kw)


def section_starts(text: str) -> list[tuple[float, str]]:
    """Start time of each '% label' comment, by parsing the score up to that comment."""
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if i >= 8 and line.startswith("% "):
            label = line[2:].strip().lower()
            if i == 8 or all(l.startswith("% ") for l in lines[8:i]):
                out.append((0.0, label))
                continue
            prefix = "\n".join(lines[:i])
            try:
                t = float(abc_native.parse_abc(prefix).voices["Vocal"].time)
            except abc_native.AbcError:
                t = out[-1][0] if out else 0.0
            if out and out[-1][0] == t:
                out[-1] = (t, label)
            else:
                out.append((t, label))
    return out


def from_abc(text: str, name: str = "draft") -> Spec:
    score = abc_native.parse_abc(text)
    v = score.voices["Vocal"]
    notes = [Note(float(t), int(p), float(d)) for t, p, d in v.notes]
    chords = [parse_chord(float(t), s) for t, s in v.chords]
    bars = [(float(s), float(l), tuple(m)) for s, l, m in v.bars]
    spec = Spec(name, score.bpm, v.keys[0][1], bars, notes, chords, section_starts(text), abc_text=text)
    spec.key_changes = len({k for _, k in v.keys}) - 1  # G0 rejects these: scale and tonic are global
    return spec


class SidecarError(ValueError):
    pass


def attach_sidecar(spec: Spec, sidecar: dict, lyrics: Lyrics) -> Spec:
    """Assign tokens and line indices to notes. Raises SidecarError on count mismatch (gate G1)."""
    tokens: list[tuple[str, int]] = []
    for li, line in enumerate(sidecar["lines"]):
        for tok in line.split():
            tokens.append((tok, li))
    if len(tokens) != len(spec.notes):
        raise SidecarError(f"sidecar has {len(tokens)} tokens for {len(spec.notes)} vocal notes")
    for n, (tok, li) in zip(spec.notes, tokens):
        n.token = tok
        n.line = li
    spec.lyrics = lyrics
    return spec


def load_draft(abc_path: str | Path, sidecar_path: str | Path | None = None) -> Spec:
    abc_path = Path(abc_path)
    spec = from_abc(abc_path.read_text(encoding="utf-8"), abc_path.stem)
    sidecar_path = Path(sidecar_path) if sidecar_path else abc_path.with_suffix(".lyrics.json")
    if sidecar_path.exists():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        lyr_path = Path(sidecar["lyrics"])
        lyrics = load_lyrics(lyr_path if lyr_path.is_absolute() else REPO / lyr_path)
        try:
            attach_sidecar(spec, sidecar, lyrics)
        except SidecarError:
            spec.lyrics = lyrics  # left unaligned; G1 reports the mismatch
    return spec


def syllable_tokens(spec: Spec) -> list[tuple[str, Note, list[Note]]]:
    """Group notes into syllables: (syllable text, first note, all notes of its melisma)."""
    out = []
    for n in spec.notes:
        if n.token == "_" and out:
            out[-1][2].append(n)
        elif n.token:
            out.append((norm(n.token), n, [n]))
    return out
