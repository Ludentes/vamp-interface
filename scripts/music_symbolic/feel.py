"""Feel: the timing map applied at score build time (composer-fundamentals design, *Feel*).

`apply` maps a bar-relative onset (quarters) inside each beat of the bar's meter with a piecewise-linear, monotone map
that fixes the beat boundaries and sends the half-beat to r/(1+r) (2:1 sends it to two thirds). Straight is the
identity; shuffle is swing at 2:1 in 4/4 and the identity in 12/8, where the triplet feel is written. Only beats of a
whole number of quarters swing (each quarter of the beat on its own); a dotted (compound) beat or an eighth beat is
left as written. A constant laid-back offset (milliseconds, converted with the tempo) is added by `apply_events`.

Because the map is monotone and the same for every part, a push stays a push and notes that touched still touch.
This module never imports music21: meters arrive as meter.Metre (design, *Boundaries*).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction

from scripts.music_spec.meter import Metre

SHUFFLE_RATIO = 2.0
# Swing ratio against tempo. The plan's numbers: about 2:1 at 100 bpm and slower, falling linearly to 1.2 at 240 bpm,
# clamped. The jazz-style report (docs/research/sources/2026-12-21-jazz-style/report.md, line 402, jazz_standard
# table) gives part bands, not one curve: comp 1.6-2.0 and ride 2.0-2.5 at 100-200 bpm, ride ~1.3 above 250 bpm;
# the line below runs from the top of the comp band at 100 bpm to the ride's fast value, so it does not differ from
# the report enough to override (one map for every part: design, *Feel*).
SLOW_BPM, SLOW_RATIO = 100.0, 2.0
FAST_BPM, FAST_RATIO = 240.0, 1.2
KINDS = ("straight", "swing", "shuffle")


@dataclass(frozen=True)
class Feel:
    kind: str                      # straight | swing | shuffle
    ratio: float | None = None     # long:short eighth ratio; None = swing_ratio_for(bpm) (apply: 2.0)
    laid_back_ms: float = 0.0


def swing_ratio_for(bpm: float) -> float:
    """About 2:1 at 100 bpm and slower, falling linearly to 1.2:1 at 240 bpm and faster."""
    if bpm <= SLOW_BPM:
        return SLOW_RATIO
    if bpm >= FAST_BPM:
        return FAST_RATIO
    return SLOW_RATIO + (FAST_RATIO - SLOW_RATIO) * (bpm - SLOW_BPM) / (FAST_BPM - SLOW_BPM)


def _ratio(feel: Feel) -> float | None:
    """The ratio the map uses, None for the identity."""
    if feel.kind not in KINDS:
        raise ValueError(f"feel {feel.kind!r}: known feels are {list(KINDS)}")
    if feel.kind == "straight":
        return None
    if feel.kind == "shuffle":
        return feel.ratio or SHUFFLE_RATIO
    return feel.ratio or SLOW_RATIO


def _swing_quarter(x: float, r: float) -> float:
    """[0, 1] -> [0, 1] inside one quarter: 0 and 1 fixed, 1/2 sent to r/(1+r), linear on each half."""
    a = r / (1.0 + r)
    return 2.0 * a * x if x <= 0.5 else a + (x - 0.5) * 2.0 * (1.0 - a)


def apply(feel: Feel, onset_q, metre: Metre) -> float:
    """A bar-relative position (quarters) through the feel; bar-relative quarters out."""
    r = _ratio(feel)
    p = float(onset_q)
    if r is None or r == 1.0:
        return p
    start = 0.0
    for length in metre.beat_quarters:
        end = start + float(length)
        if start - 1e-12 <= p < end - 1e-12:
            if float(length) != int(length):        # a dotted or eighth beat: written as it sounds
                return p
            q0 = start + math.floor(p - start + 1e-12)
            return q0 + _swing_quarter(p - q0, r)
        start = end
    return p                                         # the bar end (or past it): unchanged


def feel_for(style) -> Feel:
    """The style's feel (Style or style name): shuffle at 2:1, swing with its ratio from the tempo, else straight."""
    if isinstance(style, str):
        from scripts.music_spec.styles import get_style
        style = get_style(style)
    kind = style.feel
    if kind == "shuffle":
        return Feel("shuffle", SHUFFLE_RATIO)
    return Feel(kind)


def resolved(feel: Feel, bpm: float) -> Feel:
    """A swing feel without a ratio gets swing_ratio_for(bpm); any other feel as it is."""
    if feel.kind == "swing" and feel.ratio is None:
        return replace(feel, ratio=swing_ratio_for(bpm))
    return feel


def _bar_at(bars, t: float):
    for b in bars:
        if b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9:
            return b
    return None


def _map(feel: Feel, t: float, bars) -> float:
    b = _bar_at(bars, t)
    if b is None:
        return t
    n, d = b[2]
    return b[0] + apply(feel, Fraction(t - b[0]).limit_denominator(10 ** 6), Metre(f"{n}/{d}"))


def apply_events(feel: Feel, events: list[tuple[float, float]], bars, bpm: float) -> list[tuple[float, float]]:
    """[(onset, end)] in song quarters through the feel, bar by bar (`bars`: Spec.bars, (start, length, (n, d))),
    plus the laid-back offset (laid_back_ms at `bpm`, in quarters). A swing feel without a ratio takes
    swing_ratio_for(bpm)."""
    f = resolved(feel, bpm)
    lag = f.laid_back_ms / 1000.0 * bpm / 60.0
    return [(_map(f, on, bars) + lag, _map(f, end, bars) + lag) for on, end in events]


def apply_notes(feel: Feel, notes: list, bars, bpm: float) -> list:
    """Notes (accomp.PNote, score.VNote: `onset` and `dur`; or (onset, pitch, dur) tuples) with onset and onset +
    dur through apply_events; pitch, velocity and every other field kept."""
    events = [((n[0], n[0] + n[2]) if isinstance(n, tuple) else (n.onset, n.onset + n.dur)) for n in notes]
    out = []
    for n, (on, end) in zip(notes, apply_events(feel, events, bars, bpm)):
        out.append((on, n[1], end - on) if isinstance(n, tuple) else replace(n, onset=on, dur=end - on))
    return out


def apply_hits(feel: Feel, hits: list, bars, bpm: float) -> list:
    """patterns.DrumHit list with onset_q through apply_events; kind and velocity kept."""
    from scripts.music_symbolic.patterns import DrumHit
    moved = apply_events(feel, [(h.onset_q, h.onset_q) for h in hits], bars, bpm)
    return [DrumHit(on, h.kind, h.vel) for h, (on, _) in zip(hits, moved)]


def apply_song(feel: Feel, song):
    """The song with its vocal and instrumental melody through the feel, and the lyric line spans recomputed from
    the moved vocal (the words keep their note indices: the order does not change)."""
    bars, bpm = song.spec.bars, song.spec.bpm
    vocal = apply_notes(feel, song.vocal, bars, bpm)
    spans: dict = {}
    for v in vocal:
        if v.line >= 0:
            a, b = spans.get(v.line, (v.onset, v.onset + v.dur))
            spans[v.line] = (min(a, v.onset), max(b, v.onset + v.dur))
    return replace(song, vocal=vocal, rh_melody=apply_notes(feel, song.rh_melody, bars, bpm),
                   line_spans=[spans[k] for k in sorted(spans)])
