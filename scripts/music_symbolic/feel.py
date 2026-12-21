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
# Swing ratio against tempo, from the jazz-style report (docs/research/sources/2026-12-21-jazz-style/report.md,
# jazz_standard table, lines 402-404; the brief lets the report override the plan's 2.0 -> 1.2 line, slice-4 fix
# round 1 ruling): the vocal swings 1.3-1.5 at 100-200 bpm (line 402; one map for every part, design *Feel*, so the
# vocal's band sets it); a ballad at 55-80 bpm has no 2:1 eighths (line 403: straight eighths here); laid back,
# vocal 20-30 ms late (line 404: VOCAL_LAID_BACK_MS). Piecewise linear through these points, clamped outside:
SWING_CURVE = ((80.0, 1.0), (100.0, 1.5), (200.0, 1.3))   # (bpm, long:short eighth ratio)
DEFAULT_SWING_RATIO = 1.5      # apply() on a swing Feel without a ratio (no tempo to read it from)
VOCAL_LAID_BACK_MS = 20.0      # jazz_standard (swing): the vocal sits this much behind the band
KINDS = ("straight", "swing", "shuffle")


@dataclass(frozen=True)
class Feel:
    kind: str                      # straight | swing | shuffle
    ratio: float | None = None     # long:short eighth ratio; None = swing_ratio_for(bpm) (apply: 1.5)
    laid_back_ms: float = 0.0      # a constant delay; the build gives it to the vocal only (parts_feel)


def swing_ratio_for(bpm: float) -> float:
    """Straight (1.0) at 80 bpm and slower, rising to 1.5 at 100 bpm, easing to 1.3 at 200 bpm and faster."""
    pts = SWING_CURVE
    if bpm <= pts[0][0]:
        return pts[0][1]
    for (b0, r0), (b1, r1) in zip(pts, pts[1:]):
        if bpm <= b1:
            return r0 + (r1 - r0) * (bpm - b0) / (b1 - b0)
    return pts[-1][1]


def _ratio(feel: Feel) -> float | None:
    """The ratio the map uses, None for the identity."""
    if feel.kind not in KINDS:
        raise ValueError(f"feel {feel.kind!r}: known feels are {list(KINDS)}")
    if feel.kind == "straight":
        return None
    if feel.kind == "shuffle":
        return feel.ratio or SHUFFLE_RATIO
    return feel.ratio or DEFAULT_SWING_RATIO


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
    """The style's feel (Style or style name): shuffle at 2:1; swing with its ratio from the tempo and the vocal
    VOCAL_LAID_BACK_MS behind; else straight."""
    if isinstance(style, str):
        from scripts.music_spec.styles import get_style
        style = get_style(style)
    kind = style.feel
    if kind == "shuffle":
        return Feel("shuffle", SHUFFLE_RATIO)
    if kind == "swing":
        return Feel("swing", None, VOCAL_LAID_BACK_MS)
    return Feel(kind)


def parts_feel(feel: Feel) -> Feel:
    """The feel for the band (accompaniment parts, drum hits, the instrumental melody): the same timing map without
    the vocal's laid-back delay."""
    return replace(feel, laid_back_ms=0.0)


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


def _map(feel: Feel, t: float, bars, straight: frozenset = frozenset()) -> float:
    b = _bar_at(bars, t)
    if b is None:
        return t
    if _beat_key(t, b) in straight:
        return t
    n, d = b[2]
    return b[0] + apply(feel, Fraction(t - b[0]).limit_denominator(10 ** 6), Metre(f"{n}/{d}"))


def _beat_key(t: float, b) -> tuple:
    """(bar start, whole quarter of the bar) holding song time t."""
    return (round(b[0], 6), math.floor(t - b[0] + 1e-9))


def on_triplet_grid(t: float, b) -> bool:
    """t sits at 1/3 or 2/3 of a quarter in its bar (a written triplet eighth position, not an eighth or a
    sixteenth)."""
    x = (t - b[0]) % 1.0
    return any(abs(x - k / 3) < 1e-6 for k in (1, 2))


def triplet_beats(events: list[tuple[float, float]], bars) -> frozenset:
    """The beats (bar start, whole quarter) where an event starts or ends on the triplet grid: written triplets,
    which the swing and shuffle leave in place (final review I3; a swung pair already is a triplet-like long-short,
    so only straight-eighth offbeats move). The whole beat stays straight so the map remains monotone."""
    out = set()
    for ev in events:
        for t in ev:
            b = _bar_at(bars, t)
            if b is not None and on_triplet_grid(t, b):
                out.add(_beat_key(t, b))
    return frozenset(out)


def apply_events(feel: Feel, events: list[tuple[float, float]], bars, bpm: float) -> list[tuple[float, float]]:
    """[(onset, end)] in song quarters through the feel, bar by bar (`bars`: Spec.bars, (start, length, (n, d))),
    plus the laid-back offset (laid_back_ms at `bpm`, in quarters). A swing feel without a ratio takes
    swing_ratio_for(bpm). A beat holding a written triplet position (triplet_beats) is left straight."""
    f = resolved(feel, bpm)
    lag = f.laid_back_ms / 1000.0 * bpm / 60.0
    straight = triplet_beats(events, bars) if _ratio(f) not in (None, 1.0) else frozenset()
    return [(_map(f, on, bars, straight) + lag, _map(f, end, bars, straight) + lag) for on, end in events]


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
    vocal = apply_notes(feel, song.vocal, bars, bpm)            # the vocal: laid back when the feel says so
    spans: dict = {}
    for v in vocal:
        if v.line >= 0:
            a, b = spans.get(v.line, (v.onset, v.onset + v.dur))
            spans[v.line] = (min(a, v.onset), max(b, v.onset + v.dur))
    return replace(song, vocal=vocal, rh_melody=apply_notes(parts_feel(feel), song.rh_melody, bars, bpm),
                   line_spans=[spans[k] for k in sorted(spans)])
