"""A drafted song spec: native YuE2 ABC (melody + chord symbols) plus a lyric sidecar.

Sidecar `<draft>.lyrics.json`:
    {"lyrics": "data/song_spec/lyrics/umka.ru.txt",
     "lines": ["В тём ных за лах ...", ...],
     "style": "electro_swing",          # optional: a styles.py profile; absent = common practice
     "keys": [[0.0, "F dorian"], [32.0, "G dorian"]]}   # optional: declared keys (harmony.KeySpec names) by
                                        # start in quarters; absent = the ABC K: fields (major/minor)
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
from .harmony import KeySpec, analyse, parse_key
from .lyrics import Lyrics, load_lyrics, norm
from .meter import GROUPINGS, Metre, felt
from .styles import get_style

REPO = Path(__file__).resolve().parents[2]

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY_INTERVALS = {  # canonical chord qualities -> intervals above the root (extensions included)
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "add9": (0, 4, 7, 2), "madd9": (0, 3, 7, 2), "add11": (0, 4, 7, 5), "69": (0, 4, 7, 9, 2), "m69": (0, 3, 7, 9, 2),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10),
    "7sus4": (0, 5, 7, 10), "m(maj7)": (0, 3, 7, 11), "7#5": (0, 4, 8, 10), "7b5": (0, 4, 6, 10),
    "maj7#5": (0, 4, 8, 11), "maj7#11": (0, 4, 7, 11, 6),
    "9": (0, 4, 7, 10, 2), "maj9": (0, 4, 7, 11, 2), "m9": (0, 3, 7, 10, 2), "9sus4": (0, 5, 7, 10, 2),
    "11": (0, 7, 10, 2, 5), "m11": (0, 3, 7, 10, 2, 5),          # dominant 11th: the third is left out
    "13": (0, 4, 7, 10, 2, 9), "maj13": (0, 4, 7, 11, 2, 9), "m13": (0, 3, 7, 10, 2, 9),  # 11th left out
    "13sus4": (0, 5, 7, 10, 2, 9), "7alt": (0, 4, 10, 1, 3, 6, 8),
    "maj11": (0, 4, 7, 11, 2, 5), "9#5": (0, 2, 4, 8, 10), "7sus4b9": (0, 5, 7, 10, 1),
}
QUALITY_ALIASES = {  # common lead-sheet spellings -> canonical
    "maj": "", "M": "", "min": "m", "mi": "m", "-": "m", "+": "aug", "°": "dim", "o": "dim",
    "M7": "maj7", "ma7": "maj7", "Δ": "maj7", "Δ7": "maj7", "M9": "maj9", "Δ9": "maj9", "M13": "maj13",
    "min7": "m7", "mi7": "m7", "-7": "m7", "min9": "m9", "-9": "m9", "min11": "m11", "min13": "m13",
    "ø": "m7b5", "ø7": "m7b5", "°7": "dim7", "o7": "dim7", "aug7": "7#5", "+7": "7#5",
    "mM7": "m(maj7)", "m(M7)": "m(maj7)", "mmaj7": "m(maj7)", "minmaj7": "m(maj7)",
    "add2": "add9", "madd2": "madd9", "sus": "sus4", "7sus": "7sus4", "9sus": "9sus4", "13sus": "13sus4",
    "6/9": "69", "6add9": "69", "m6/9": "m69", "dom7": "7", "alt": "7alt",
    "M11": "maj11", "Δ11": "maj11", "maj#11": "maj7#11", "M7#11": "maj7#11", "Δ#11": "maj7#11",
    "+9": "9#5", "aug9": "9#5", "9+": "9#5", "9+5": "9#5", "7+5": "7#5", "7+": "7#5", "7-5": "7b5", "m7-5": "m7b5",
    "(add9)": "add9", "m(add9)": "madd9", "mMaj7": "m(maj7)", "mmaj7": "m(maj7)", "minmaj7": "m(maj7)",
    "add13": "6", "7b9sus4": "7sus4b9", "7sus4(b9)": "7sus4b9", "sus4b9": "7sus4b9",
}
ALTERATIONS = {"b9": 1, "9": 2, "#9": 3, "11": 5, "#11": 6, "b13": 8, "13": 9}
SPELLINGS = {  # canonical chord quality -> music21 interval names from the root, one per QUALITY_INTERVALS entry
    "": ("P1", "M3", "P5"), "m": ("P1", "m3", "P5"), "dim": ("P1", "m3", "d5"), "aug": ("P1", "M3", "A5"),
    "5": ("P1", "P5"), "sus4": ("P1", "P4", "P5"), "sus2": ("P1", "M2", "P5"),
    "6": ("P1", "M3", "P5", "M6"), "m6": ("P1", "m3", "P5", "M6"),
    "add9": ("P1", "M3", "P5", "M9"), "madd9": ("P1", "m3", "P5", "M9"), "add11": ("P1", "M3", "P5", "P11"),
    "69": ("P1", "M3", "P5", "M6", "M9"), "m69": ("P1", "m3", "P5", "M6", "M9"),
    "7": ("P1", "M3", "P5", "m7"), "maj7": ("P1", "M3", "P5", "M7"), "m7": ("P1", "m3", "P5", "m7"),
    "dim7": ("P1", "m3", "d5", "d7"), "m7b5": ("P1", "m3", "d5", "m7"), "7sus4": ("P1", "P4", "P5", "m7"),
    "m(maj7)": ("P1", "m3", "P5", "M7"), "7#5": ("P1", "M3", "A5", "m7"), "7b5": ("P1", "M3", "d5", "m7"),
    "maj7#5": ("P1", "M3", "A5", "M7"), "maj7#11": ("P1", "M3", "P5", "M7", "A11"),
    "9": ("P1", "M3", "P5", "m7", "M9"), "maj9": ("P1", "M3", "P5", "M7", "M9"), "m9": ("P1", "m3", "P5", "m7", "M9"),
    "9sus4": ("P1", "P4", "P5", "m7", "M9"),
    "11": ("P1", "P5", "m7", "M9", "P11"), "m11": ("P1", "m3", "P5", "m7", "M9", "P11"),
    "13": ("P1", "M3", "P5", "m7", "M9", "M13"), "maj13": ("P1", "M3", "P5", "M7", "M9", "M13"),
    "m13": ("P1", "m3", "P5", "m7", "M9", "M13"), "13sus4": ("P1", "P4", "P5", "m7", "M9", "M13"),
    "7alt": ("P1", "M3", "m7", "m9", "A9", "A11", "m13"),
    "maj11": ("P1", "M3", "P5", "M7", "M9", "P11"), "9#5": ("P1", "M3", "A5", "m7", "M9"),
    "7sus4b9": ("P1", "P4", "P5", "m7", "m9"),
}
ALTERATION_NAMES = {"b9": "m9", "9": "M9", "#9": "A9", "11": "P11", "#11": "A11", "b13": "m13", "13": "M13",
                    "b5": "d5", "#5": "A5"}
_NATURAL_NAMES = {"9": "M9", "11": "P11", "13": "M13", "5": "P5"}


def quality_intervals(quality: str) -> tuple[str, tuple[int, ...]]:
    """-> (canonical quality, intervals). Accepts the table, its aliases, and a base quality followed by
    alterations, bare or in parentheses: G7b9, G7#9#11, G13b9, C7(b9,#11), Cmaj7(#11), G7b5, G7#5."""
    q = QUALITY_ALIASES.get(quality, quality)
    if q in QUALITY_INTERVALS:
        return q, QUALITY_INTERVALS[q]
    alt = r"[b#]?(?:5|9|11|13)"
    for k in range(len(quality), -1, -1):  # longest base first: 13b9 = 13 + b9, not 1 + 3b9
        head, tail = quality[:k], quality[k:]
        base = QUALITY_ALIASES.get(head, head)
        alts = re.findall(r"([b#]?)(5|9|11|13)", tail)
        well_formed = re.fullmatch(rf"(?:{alt})+|\(\s*{alt}(?:\s*,?\s*{alt})*\s*\)", tail)
        if base not in QUALITY_INTERVALS or not alts or not well_formed or (not head and tail[0] not in "b#("):
            continue
        if head in ("maj", "M", "Δ") and any(n in ("9", "11", "13") and not a for a, n in alts):
            raise ValueError(f"ambiguous chord quality {quality!r}: write maj9, maj11, maj13 or maj7(#11)")
        if len(set(alts)) != len(alts) or any(("", n) in alts and a for a, n in alts):
            raise ValueError(f"chord quality {quality!r} names a degree twice, or both plain and altered")
        ivs = set(QUALITY_INTERVALS[base])
        for acc, num in alts:
            if num == "5":
                ivs.discard(7)
                ivs.add(6 if acc == "b" else 8 if acc == "#" else 7)
            else:
                if acc:  # an altered tension replaces its natural form
                    ivs.discard(ALTERATIONS[num])
                ivs.add(ALTERATIONS[acc + num])
        return base + "(" + ",".join(a + n for a, n in alts) + ")", tuple(sorted(ivs))
    raise ValueError(f"unknown chord quality {quality!r}; known: {sorted(QUALITY_INTERVALS)} plus aliases "
                     f"({', '.join(sorted(k for k in QUALITY_ALIASES if k))}) and alterations like 7b9, 7#11, 13b9")


def quality_spelling(quality: str) -> tuple[str, ...]:
    """The chord quality's interval names from the root (music21 names: P1, M3, m7, A11 ...): the SPELLINGS entry of
    its base, an altered tension replacing its natural form by name (b9 replaces M9, #11 replaces P11, b5 and #5
    replace P5), ordered by interval number. Same parse path and errors as quality_intervals."""
    canonical, _ = quality_intervals(quality)
    if canonical in SPELLINGS:
        return SPELLINGS[canonical]
    base, alts = re.fullmatch(r"(.*?)\((.*)\)", canonical).groups()
    names = list(SPELLINGS[base])
    for alt in alts.split(","):
        num = alt.lstrip("b#")
        if alt != num:  # an altered tension replaces its natural form
            names = [n for n in names if n != _NATURAL_NAMES[num]]
        name = ALTERATION_NAMES.get(alt, "P5" if alt == "5" else None)
        if name not in names:
            names.append(name)
    return tuple(sorted(names, key=lambda n: int(n[1:])))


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
    root_name: str = ""      # spelled as written (Bb, F#, Ebb); "" for chords built without a symbol
    bass_name: str = ""      # the slash bass as written, else the root
    spelling: tuple = ()     # music21 interval names from the root (quality_spelling)

    @property
    def intervals(self) -> frozenset:
        return frozenset((pc - self.root) % 12 for pc in self.pcs)

    @property
    def triad(self) -> str:
        """Root + triad quality, the YuE2 D.1 chord label (extensions and inversions dropped), read from the
        chord's intervals so every spelling and extension maps the same way."""
        iv = self.intervals
        if 4 in iv:  # a major third wins: #9 chords and 7alt are dominant (major) chords
            tq = "aug" if 8 in iv and 7 not in iv and 11 not in iv and not (1 in iv or 3 in iv or 6 in iv) else ""
        elif 3 in iv:
            tq = "dim" if 6 in iv and 7 not in iv else "m"
        else:
            tq = "sus" if 2 in iv or 5 in iv else ""  # C5, a power chord, counts as major
        return f"{self.root}{tq}"

    @property
    def dominant(self) -> bool:
        """A dominant-type chord: major third and minor seventh (7, 9, 13, 7b9, 7alt ...) or 7sus4-family."""
        iv = self.intervals
        return 10 in iv and 11 not in iv and (4 in iv or (5 in iv and 3 not in iv))


def native_symbol(symbol: str) -> str:
    """The nearest chord the YuE2 ABC dialect accepts (abc_native.QUALITIES, vendored, not to be edited): the
    native quality with the same triad label that shares the most notes and adds the fewest. G13sus4 -> G7sus4,
    C6/9 -> C6, Cmaj9 -> Cmaj7, G7b9 -> G7, Cadd9 -> C. The full symbol travels in the sidecar."""
    c = parse_chord(0.0, symbol)
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)(.*?)(/[A-G](?:bb|##|b|#)?)?", symbol)
    if c.quality in abc_native.QUALITIES:  # native, perhaps spelled another way (Bø7, CM7, C-7)
        return m.group(1) + c.quality + (m.group(3) or "")
    best = None
    for q in abc_native.QUALITIES:
        n = parse_chord(0.0, "C" + q)
        if n.triad[1:] != c.triad.lstrip("0123456789"):
            continue
        score = len(n.intervals & c.intervals) - 2 * len(n.intervals - c.intervals)
        if best is None or score > best[0]:
            best = (score, q)
    return m.group(1) + (best[1] if best else "") + (m.group(3) or "")


def parse_chord(time: float, symbol: str) -> Chord:
    m = re.fullmatch(r"([A-G](?:bb|##|b|#)?)(.*?)(?:/([A-G](?:bb|##|b|#)?))?", symbol)
    root = pitch_class(m.group(1))
    quality, ivs = quality_intervals(m.group(2))
    pcs = frozenset((root + i) % 12 for i in ivs)
    bass = pitch_class(m.group(3)) if m.group(3) else root
    return Chord(time, symbol, root, quality, pcs, bass, m.group(1), m.group(3) or m.group(1),
                 quality_spelling(m.group(2)))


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
    style: str = "common_practice"  # name of a styles.Style profile; set from the sidecar by attach_sidecar
    keys: list = field(default_factory=list)      # [(start in quarters, KeySpec)]: the declared keys (load_draft)
    abc_keys: list = field(default_factory=list)  # [(start in quarters, ABC K: string)] as the ABC wrote them
    meter_groups: list = field(default_factory=list)  # [(start in quarters, "3+2" or None)]: the sidecar's beat
    #                                                   groupings (load_draft); none = every bar ungrouped
    timing: list = field(default_factory=list)      # [(onset, dur) as Fractions of a quarter]: the sidecar's exact
    #                                                 vocal timing (triplets); the notes carry it as floats
    abc_timing: list = field(default_factory=list)  # [(onset, dur)] of the vocal notes as the ABC wrote them, kept
    #                                                 when the sidecar has timing (G0 compares the two)
    riff: str | None = None   # the lead sheet's `riff:` figure (sidecar "riff"), chord-relative degrees per eighth
    #                           (patterns.parse_riff); None = the style's default_riff

    def key_at(self, t: float) -> KeySpec:
        """The declared key in force at time t (quarters); the ABC's first K: when no keys are known."""
        active = None
        for start, k in self.keys:
            if start <= t + 1e-9:
                active = k
        return active if active is not None else parse_key(self.key)

    def progressions(self) -> list:
        """[(index of its first chord in `chords`, harmony.Progression)]: one progression per run of chords in the
        same declared key, the next run's first chord as the run's `next_symbol`."""
        st = get_style(self.style)
        out, i = [], 0
        while i < len(self.chords):
            key = self.key_at(self.chords[i].time)
            j = i
            while j < len(self.chords) and self.key_at(self.chords[j].time) == key:
                j += 1
            nxt = self.chords[j].symbol if j < len(self.chords) else None
            out.append((i, analyse([c.symbol for c in self.chords[i:j]], key, st, nxt)))
            i = j
        return out

    def readings(self) -> list:
        """harmony's reading of every chord in `chords`, in the key in force at its time."""
        return [r for _, prog in self.progressions() for r in prog.readings]

    @property
    def end(self) -> float:
        """The end of the last bar, in quarters (the last note's end if the draft has no bars)."""
        if self.bars:
            return self.bars[-1][0] + self.bars[-1][1]
        return max((n.onset + n.dur for n in self.notes), default=0.0)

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

    def groups_at(self, t: float) -> str | None:
        """The sidecar's beat grouping in force at time t (None: ungrouped)."""
        active = None
        for start, g in self.meter_groups:
            if start <= t + 1e-9:
                active = g
        return active

    def metre_at(self, t: float) -> Metre:
        """The meter of the bar at time t (quarters), with the grouping in force when it is one meter.Metre accepts
        for the bar's signature (G0 names any other: meter_problems)."""
        n, d = self.bar_at(t)[2]
        ts, g = f"{n}/{d}", self.groups_at(t)
        return Metre(ts, g if g in GROUPINGS.get(ts, ()) else None)

    def beat_at(self, t: float) -> float:
        """The length in quarters of the beat containing time t (meter.Metre.beat_at)."""
        start = self.bar_at(t)[0]
        return float(self.metre_at(t).beat_at(t - start))

    def next_beat(self, t: float) -> float:
        """The first beat start strictly after time t (the bar's end when no beat is left in the bar)."""
        start = self.bar_at(t)[0]
        return start + float(self.metre_at(t).next_beat(t - start))

    def metric_weight(self, t: float) -> float:
        """GTTM-style weight of time t: the bar's meter.Metre weight (downbeat 1, mid-bar strong beat 0.75, beat 0.5,
        half beat 0.25, else 0.125)."""
        start = self.bar_at(t)[0]
        return self.metre_at(t).weight(t - start)

    def felt_onsets(self) -> dict[int, float]:
        """The push rule (meter.felt) on this draft: id(first note of a pushed stressed syllable) -> the onset (in
        quarters) where it is felt. Empty for a style without pushes, or when the lyrics are not aligned."""
        st = get_style(self.style)
        if not st.syncopation.push_offsets or self.lyrics is None:
            return {}
        toks = syllable_tokens(self)
        if len(toks) != len(self.lyrics.syllables):
            return {}
        offs = tuple(d / 2 for d in st.syncopation.push_offsets)  # eighths -> quarters
        out = {}
        end = self.end  # the song's last syllable is not pushed onto a beat at or after the end
        for i, ((_, first, _), syl) in enumerate(zip(toks, self.lyrics.syllables)):
            if not syl.stressed:
                continue
            nxt = toks[i + 1][1].onset if i + 1 < len(toks) else end
            f = felt(first.onset, nxt, offs, self.metric_weight)
            if f != first.onset:
                out[id(first)] = f
        return out

    def felt_pitch_onsets(self) -> dict[int, float]:
        """felt_onsets restricted to the pushes whose first note itself (with any rest after it) reaches the felt
        beat: only then is its pitch judged against the chord there. When a melisma note takes the beat, the first
        note sounds only under its onset chord (review of the electro-swing branch, Medium)."""
        felt = self.felt_onsets()
        if not felt:
            return {}
        out = {}
        for n, nxt in zip(self.notes, self.notes[1:] + [None]):
            f = felt.get(id(n))
            if f is not None and (nxt is None or nxt.onset > f + 1e-9):
                out[id(n)] = f
        return out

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
                       sections=list(self.sections), keys=list(self.keys), abc_keys=list(self.abc_keys),
                       meter_groups=list(self.meter_groups), timing=list(self.timing),
                       abc_timing=list(self.abc_timing), **kw)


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
    abc_keys = []
    for t, k in v.keys:
        if not abc_keys or abc_keys[-1][1] != k:
            abc_keys.append((float(t), k))
    spec = Spec(name, score.bpm, v.keys[0][1], bars, notes, chords, section_starts(text), abc_text=text,
                abc_keys=abc_keys)
    spec.keys = [(t, parse_key(k)) for t, k in abc_keys]   # major/minor from K:; load_draft joins the sidecar's
    return spec


class SidecarError(ValueError):
    pass


def attach_sidecar(spec: Spec, sidecar: dict, lyrics: Lyrics) -> Spec:
    """Assign tokens and line indices to notes, and the style. Raises SidecarError on count mismatch (gate G1);
    an unknown style raises ValueError (not swallowed: the scorers would apply the wrong rules)."""
    spec.style = get_style(sidecar.get("style")).name
    if sidecar.get("chords"):  # full chord symbols; the ABC holds their nearest YuE2-native forms
        full = [parse_chord(float(t), sym) for t, sym in sidecar["chords"]]
        if len(full) != len(spec.chords) or any(abs(f.time - c.time) > 1e-6 or native_symbol(f.symbol) != c.symbol
                                                for f, c in zip(full, spec.chords)):
            raise ValueError("sidecar chords do not match the ABC chords")  # not SidecarError: must not be swallowed
        spec.chords = full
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
        if sidecar.get("keys"):   # the declared keys (modes the ABC cannot carry); key_problems checks the join
            spec.keys = [(float(t), parse_key(name)) for t, name in sidecar["keys"]]
        if sidecar.get("meter_groups"):   # beat groupings (the ABC writes plain M:5/4); meter_problems checks them
            spec.meter_groups = [(float(t), g) for t, g in sidecar["meter_groups"]]
        if sidecar.get("riff"):   # the composer's riff/ostinato figure (patterns.riff_part reads it)
            spec.riff = sidecar["riff"]
        if sidecar.get("timing"):   # exact triplet timing (the ABC has the nearest 32nds); timing_problems checks
            spec.timing = [(Fraction(o), Fraction(d)) for o, d in sidecar["timing"]]
            spec.abc_timing = [(n.onset, n.dur) for n in spec.notes]
            if len(spec.timing) == len(spec.notes):
                for n, (o, d) in zip(spec.notes, spec.timing):
                    n.onset, n.dur = float(o), float(d)
    return spec


def key_problems(spec: Spec) -> str | None:
    """Gate G0's key check: a sidecar key whose signature differs from the ABC K: in force at its time; a key
    change inside a lyric line; a key change that is neither at a section start nor at a line start after a pivot
    chord (diatonic in both keys). None when the keys are fine."""
    out = []
    for t, k in spec.keys:
        abc = next((a for s, a in reversed(spec.abc_keys) if s <= t + 1e-9), spec.key)
        if abc != k.abc_key():
            out.append(f"sidecar key {k} at q{t:g} has the signature of K:{k.abc_key()}, the ABC says K:{abc}")
    for s, a in spec.abc_keys:
        if spec.key_at(s).abc_key() != a and not any(abs(s - t) < 1e-6 for t, _ in spec.keys):
            out.append(f"the ABC changes to K:{a} at q{s:g} where the sidecar keeps {spec.key_at(s)}")
    if out:
        return "; ".join(out)
    starts = [s for s, _ in spec.sections]
    spans = [(ns[0].onset, ns[-1].onset + ns[-1].dur, li) for li, ns in sorted(spec.line_notes().items())]
    for (t0, old), (t, new) in zip(spec.keys, spec.keys[1:]):
        inside = next((li for a, b, li in spans if a + 1e-6 < t < b - 1e-6), None)
        if inside is not None:
            out.append(f"key change to {new} at q{t:g} inside line {inside + 1}: a key change goes at a section "
                       "start, or at a line start after a pivot chord")
            continue
        if any(abs(t - s) < 1e-6 for s in starts):
            continue                                      # a direct modulation at a section start
        before = spec.chord_at(t - 1e-6)
        pivot = before is not None and all(
            analyse([before.symbol], k, get_style(spec.style)).readings[0].kind in ("diatonic", "modal")
            for k in (old, new))
        if not pivot:
            out.append(f"key change to {new} at q{t:g} is not at a section start, and the chord before it "
                       f"({before.symbol if before else 'none'}) is no pivot (diatonic in both {old} and {new})")
    return "; ".join(out) or None


def timing_problems(spec: Spec) -> str | None:
    """Gate G0's timing check: the sidecar's exact vocal timing against the ABC's (rounded to 32nds): a note more
    than a 32nd off, or a bar whose sung time differs. None when they agree (or there is no sidecar timing)."""
    if not spec.timing:
        return None
    if len(spec.timing) != len(spec.abc_timing):
        return f"sidecar timing has {len(spec.timing)} notes, the ABC {len(spec.abc_timing)}"
    for k, ((o, d), (ao, ad)) in enumerate(zip(spec.timing, spec.abc_timing)):
        if abs(float(o) - ao) > 0.125 + 1e-9 or abs(float(d) - ad) > 0.125 + 1e-9:
            return f"sidecar timing differs from the ABC by more than a 32nd at note {k + 1}"

    def sung(notes, start, end):
        return sum(max(0.0, min(end, float(o) + float(d)) - max(start, float(o))) for o, d in notes)
    for b, (start, length, _) in enumerate(spec.bars):
        if abs(sung(spec.timing, start, start + length) - sung(spec.abc_timing, start, start + length)) > 1e-6:
            return f"sidecar timing beat sum differs in bar {b + 1}"
    return None


def meter_problems(spec: Spec) -> str | None:
    """Gate G0's meter check: a sidecar grouping that does not sum to the ABC bar it starts in, or that meter.Metre
    does not accept for that signature. None when the groupings are fine (or there are none)."""
    out = []
    for t, g in spec.meter_groups:
        if g is None:
            continue
        n, d = spec.bar_at(t)[2]
        ts = f"{n}/{d}"
        try:
            total = sum(int(x) for x in str(g).split("+"))
        except ValueError:
            total = None
        if total != n:
            out.append(f"sidecar meter_groups {g} at q{t:g} do not sum to the ABC bar ({ts})")
        elif g not in GROUPINGS.get(ts, ()):
            out.append(f"sidecar meter_groups {g} at q{t:g}: {ts} as {g} is not a grouping meter.Metre accepts "
                       f"({', '.join(f'{m} as {x}' for m, xs in GROUPINGS.items() for x in xs)})")
    return "; ".join(out) or None


def syllable_tokens(spec: Spec) -> list[tuple[str, Note, list[Note]]]:
    """Group notes into syllables: (syllable text, first note, all notes of its melisma)."""
    out = []
    for n in spec.notes:
        if n.token == "_" and out:
            out[-1][2].append(n)
        elif n.token:
            out.append((norm(n.token), n, [n]))
    return out
