"""Meter theory on music21: bar lengths, beats, beat groups and metric weights on our five-level scale.

This module and `harmony` are the only places music21 enters the composer (composer-fundamentals design,
*Boundaries*). music21 parses the time signature (`TimeSignature`, `barDuration`) and is the reference the weights are
checked against (`beatStrength`, tests/music_spec/test_meter.py); the weights themselves are built by rule on our
scale, because every validator threshold (`>= 0.5` a beat, `== 1.0` a downbeat, `<= 0.25` between beats) and every
calibrated score reads that scale (design, *Interface of `meter`*):

    downbeat 1, secondary group start (mid-bar) 0.75, beat 0.5, division 0.25, subdivision 0.125.

Ungrouped meters (any n/2, n/4, n/8) follow the legacy rule, today's `Spec.metric_weight` and `Spec.beat_length`
exactly, so the five old meters and the odd meters of the tracked yue2 drafts score as before. The grouped forms
(`GROUPINGS`) follow the group rule: group starts are beats, the first after the downbeat 0.75.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

GROUPINGS = {"5/4": ("3+2", "2+3"), "7/8": ("2+2+3", "3+2+2"), "7/4": ("4+3",), "9/8": ("2+2+2+3",)}
METER_ORDER = ("2/4", "3/4", "4/4", "6/8", "12/8")   # the display order of the meters a style lists
ACCEPTED = ("any n/2, n/4, n/8 without groups; with groups: 5/4 as 3+2 or 2+3, 7/8 as 2+2+3 or 3+2+2, 7/4 as 4+3, "
            "9/8 as 2+2+2+3")
GRID = 12          # table points per quarter: sixteenths and triplet eighths
_TOL = 1e-6
_ACE_FIELDS = {2, 3, 4, 6}   # ACE's time-signature field (acestep/constrained_logits_processor.py)
_ACE_FIXED = {"2/4": "2", "3/4": "3", "4/4": "4", "6/8": "6", "12/8": "4"}


def _m21_meter():
    """music21.meter, imported on first need."""
    from music21 import meter as m21meter
    return m21meter


class Metre:
    """One time signature with its optional beat grouping. The constructor is cached: `Metre("4/4") is
    Metre("4/4")`, so callers construct freely (the rhythm search calls it in its inner loop)."""
    _cache: dict = {}

    def __new__(cls, ts: str, groups: str | None = None):
        inst = cls._cache.get((ts, groups))
        if inst is None:
            inst = super().__new__(cls)
            inst._built = False
            cls._cache[(ts, groups)] = inst
        return inst

    def __init__(self, ts: str, groups: str | None = None):
        if self._built:
            return
        try:
            self._build(ts, groups)
        except ValueError:
            Metre._cache.pop((ts, groups), None)
            raise
        self._built = True

    def _build(self, ts: str, groups: str | None) -> None:
        m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(ts))
        if not m or int(m.group(1)) < 1 or int(m.group(2)) not in (2, 4, 8):
            raise ValueError(f"meter {ts!r}: accepted are {ACCEPTED}")
        n, d = int(m.group(1)), int(m.group(2))
        ts = f"{n}/{d}"
        if groups is not None and groups not in GROUPINGS.get(ts, ()):
            raise ValueError(f"meter {ts} with groups {groups!r}: accepted are {ACCEPTED}")
        try:
            m21_ts = _m21_meter().TimeSignature(ts if groups is None else f"{groups}/{d}")
        except Exception as e:  # noqa: BLE001 - every music21 failure is a ValueError here
            raise ValueError(f"meter {ts!r}: music21 cannot read it ({e}); accepted are {ACCEPTED}") from e
        self.ts, self.groups, self.n, self.d = ts, groups, n, d
        self.bar_quarters = Fraction(4 * n, d)
        if Fraction(m21_ts.barDuration.quarterLength).limit_denominator(64) != self.bar_quarters:
            raise ValueError(f"meter {ts!r}: music21 gives a bar of {m21_ts.barDuration.quarterLength} quarters")
        if groups is None:
            beat = _legacy_beat(n, d)
            self.beat_quarters = (beat,) * round(self.bar_quarters / beat)
            self.group_starts = _starts(self.beat_quarters)
            rule = _legacy_rule(self.bar_quarters, beat)
        else:
            unit = Fraction(4, d)
            sizes = tuple(int(g) for g in groups.split("+"))
            self.group_starts = _starts(tuple(g * unit for g in sizes))
            self.beat_quarters = tuple(g * unit for g in sizes) if d == 8 else (unit,) * sum(sizes)
            rule = _group_rule(self.group_starts, unit, d)
        self.beat0 = self.beat_quarters[0]
        self._beat_starts = _starts(self.beat_quarters)
        self._table = tuple(rule(Fraction(k, GRID)) for k in range(int(self.bar_quarters * GRID)))

    def __repr__(self) -> str:
        return f"Metre({self.ts!r}" + (f", {self.groups!r})" if self.groups else ")")

    def weight(self, pos: Fraction | float) -> float:
        """The weight of a bar-relative position in quarters (taken modulo the bar): the table's grid point within
        1e-6 when there is one, else 0.125 (off the sixteenth and triplet-eighth grid)."""
        if isinstance(pos, Fraction) or isinstance(pos, int):
            k = Fraction(pos) * GRID
            if k.denominator != 1:
                return 0.125
            k = int(k)
        else:
            x = float(pos) * GRID
            k = round(x)
            if abs(x - k) > _TOL * GRID:
                return 0.125
        return self._table[k % len(self._table)]

    def is_beat(self, pos) -> bool:
        return self.weight(pos) >= 0.5

    def is_downbeat(self, pos) -> bool:
        return self.weight(pos) == 1.0

    def _index(self, pos) -> int:
        """The index of the beat containing bar-relative `pos` (inside the bar)."""
        p = Fraction(pos).limit_denominator(10 ** 6) if not isinstance(pos, Fraction) else pos
        i = 0
        for k, s in enumerate(self._beat_starts):
            if s <= p + Fraction(1, 10 ** 6):
                i = k
        return i

    def beat_at(self, pos) -> Fraction:
        """The length of the beat containing bar-relative `pos` (today's `Spec.beat_length` for every ungrouped
        meter, whose beats are equal)."""
        return self.beat_quarters[self._index(pos)]

    def next_beat(self, pos) -> Fraction:
        """The first beat start strictly after bar-relative `pos`; `bar_quarters` when none is left in the bar."""
        p = Fraction(pos).limit_denominator(10 ** 6) if not isinstance(pos, Fraction) else pos
        return next((s for s in self._beat_starts if s > p), self.bar_quarters)

    def ace_timesignature(self) -> tuple[str, str]:
        """(ACE's time-signature field, caption words). The field takes 2, 3, 4 or 6: a meter it cannot name sends
        its number of beat groups when that fits, else "4"; the words name the real meter (design, *ACE*)."""
        words = "" if self.ts == "4/4" and self.groups is None else f"in {self.ts}"
        if self.groups is None and self.ts in _ACE_FIXED:
            return _ACE_FIXED[self.ts], words
        count = len(self.group_starts) if self.groups is not None else len(self.beat_quarters)
        return (str(count) if count in _ACE_FIELDS else "4"), words


def _starts(lengths: tuple) -> tuple:
    out, acc = [], Fraction(0)
    for x in lengths:
        out.append(acc)
        acc += x
    return tuple(out)


def _legacy_beat(n: int, d: int) -> Fraction:
    """Today's `Spec.beat_length`: compound n/8 (and 3/8) in dotted quarters, other n/8 in eighths, else 4/d."""
    if d == 8:
        return Fraction(3, 2) if (n % 3 == 0 and n > 3) or n == 3 else Fraction(1, 2)
    return Fraction(4, d)


def _legacy_rule(bar: Fraction, beat: Fraction) -> Callable[[Fraction], float]:
    """Today's `Spec.metric_weight` body: downbeat 1; mid-bar 0.75 in a bar of an even number (>= 4) of beats;
    beats 0.5; divisions (half a beat, a third of a dotted-quarter beat) 0.25; else 0.125."""
    nbeats = round(bar / beat)
    sub = beat / (3 if beat == Fraction(3, 2) else 2)

    def rule(pos: Fraction) -> float:
        if pos == 0:
            return 1.0
        if nbeats % 2 == 0 and nbeats >= 4 and pos == bar / 2:
            return 0.75
        if (pos / beat).denominator == 1:
            return 0.5
        if (pos / sub).denominator == 1:
            return 0.25
        return 0.125
    return rule


def _group_rule(starts: tuple, unit: Fraction, d: int) -> Callable[[Fraction], float]:
    """The group rule (design, *Interface of `meter`*): downbeat 1; the first group start after it 0.75; other
    group starts 0.5; quarter beats inside /4 groups 0.5; the eighth members of /8 groups and the eighths of /4
    are divisions 0.25; else 0.125."""
    def rule(pos: Fraction) -> float:
        if pos == 0:
            return 1.0
        if len(starts) >= 2 and pos == starts[1]:
            return 0.75
        if pos in starts:
            return 0.5
        if d == 4 and (pos / unit).denominator == 1:
            return 0.5
        if (pos / Fraction(1, 2)).denominator == 1:
            return 0.25
        return 0.125
    return rule


def hyper_weight(bar_index: int, group_bars: int = 4) -> float:
    """Strong and weak bars, one level up: 1.0 on a group's first bar, 0.75 on the middle bar of an even group of
    at least 4 bars, else 0.5."""
    i = bar_index % group_bars
    if i == 0:
        return 1.0
    if group_bars % 2 == 0 and group_bars >= 4 and i == group_bars // 2:
        return 0.75
    return 0.5


def m21_beat_strengths(ts: str, groups: str | None, step: Fraction) -> dict:
    """music21's `beatStrength` of notes of length `step` filling one bar: {bar offset: strength}. The reference the
    weights are checked against (rank equivalence where it holds, never an inversion); not used for scoring."""
    from music21 import note, stream
    m = Metre(ts, groups)
    measure = stream.Measure()
    measure.append(_m21_meter().TimeSignature(m.ts if groups is None else f"{groups}/{m.d}"))
    for _ in range(int(m.bar_quarters / step)):
        measure.append(note.Note("C4", quarterLength=step))
    return {Fraction(x.offset).limit_denominator(48): x.beatStrength for x in measure.notes}


def bar_quarters_of(ts: str, groups: str | None = None) -> Fraction:
    """The bar length of a time signature in quarters."""
    return Metre(ts, groups).bar_quarters


def felt(p: float, next_onset: float | None, offsets, weight_at) -> float:
    """The push rule on any time unit: a stressed syllable at p, between beats (weight_at(p) < 0.5), is felt at
    p + d for the first offset d whose position has weight >= 0.5 when no next syllable starts at or before p + d
    (the syllable is held, or a rest runs through it). Otherwise it is felt where it is sung."""
    if not offsets or weight_at(p) >= 0.5:
        return p
    for d in offsets:
        if weight_at(p + d) >= 0.5 and (next_onset is None or next_onset > p + d + 1e-9):
            return p + d
    return p


def felt_position(onset_q: float, next_onset_q: float | None, ts: str, style, groups: str | None = None) -> float:
    """The push rule in quarters: `onset_q` and `next_onset_q` (the next syllable's onset, None if none follows)
    from the same origin, which must be a bar start. The style's `push_offsets` are in eighths. A style without
    pushes (common practice) gives back `onset_q` unchanged."""
    return felt(onset_q, next_onset_q, tuple(d / 2 for d in style.syncopation.push_offsets), Metre(ts, groups).weight)


# ---- syncopation ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Syncopation:
    """A note held across a stronger position (Longuet-Higgins & Lee 1984): `crossed` is the strongest position
    strictly inside the note, `size` = weight(crossed) - weight(onset)."""
    onset: Fraction
    crossed: Fraction
    size: float


def _q(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x).limit_denominator(10 ** 6)


def named_pattern_notes(onsets_durations, metre_at, named_patterns=()) -> set[int]:
    """Indices of the notes inside an occurrence of a named pattern: consecutive notes (each starting where the one
    before ends) whose durations in eighths equal the pattern, the first on a beat. `metre_at(t)` -> (bar start,
    Metre)."""
    notes = [(_q(o), _q(d)) for o, d in onsets_durations]
    out: set[int] = set()
    for _, pattern in named_patterns:
        k = len(pattern)
        for i in range(len(notes) - k + 1):
            run = notes[i:i + k]
            if any(2 * d != Fraction(e) for (_, d), e in zip(run, pattern)):
                continue
            if any(a[0] + a[1] != b[0] for a, b in zip(run, run[1:])):
                continue
            bar, m = metre_at(run[0][0])
            if m.is_beat(run[0][0] - _q(bar)):
                out.update(range(i, i + k))
    return out


def syncopations(onsets_durations, metre_at, named_patterns: tuple = ()) -> list[Syncopation]:
    """Longuet-Higgins & Lee: every note (onset, dur) held across a position stronger than its onset, at the
    strongest such position strictly inside it (the earliest on a tie); `metre_at(t)` -> (bar start, Metre). Notes
    inside a named-pattern occurrence (named_pattern_notes) are not charged. The general measure, for reporting and
    the named-pattern exemption; the score counts `offbeat_held` (today's definition)."""
    skip = named_pattern_notes(onsets_durations, metre_at, named_patterns)
    out = []
    for i, (o, d) in enumerate(onsets_durations):
        if i in skip:
            continue
        o, d = _q(o), _q(d)

        def w(t):
            bar, m = metre_at(t)
            return m.weight(t - _q(bar))
        w0, best, at = w(o), None, None
        k = int(o * GRID) + 1
        while Fraction(k, GRID) < o + d:
            t = Fraction(k, GRID)
            if t > o and (best is None or w(t) > best):
                best, at = w(t), t
            k += 1
        if best is not None and best > w0:
            out.append(Syncopation(o, at, best - w0))
    return out


def offbeat_held(onset, dur, bar_start, metre: Metre) -> bool:
    """The score's syncopation rule (score_spec.rhythm_scores, unchanged): a note starting off the beats (weight
    <= 0.25) and held past the next beat."""
    pos = onset - bar_start
    return metre.weight(pos) <= 0.25 and onset + dur > bar_start + metre.next_beat(pos) + 1e-6
