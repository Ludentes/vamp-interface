"""The performance layer: a pattern engine over chord readings and meters (composer-fundamentals design,
*Performance layer slice*).

`render(song, texture)` walks the song bar by bar and, inside each bar, chord span by chord span (accomp.chord_spans).
Every piece (one chord inside one bar) becomes a `Ctx` (the chord's reading from harmony, the next chord's reading,
the bar's meter.Metre, the bar index and its hypermetric weight, the part's register) and every part's pattern
function turns it into notes or drum hits. Patterns are written straight; the feel (feel.py) is applied afterwards
by the build, to the vocal and every part alike.

The engine never parses a chord symbol or a meter itself: readings come from Spec.readings() (harmony.analyse), meters
from Spec.bars through meter.Metre. It never imports music21 (only harmony and meter may).

The `nocturne` and `electro_swing` textures stay in accomp.py and are not ported here (design ruling, *Feel*).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from scripts.music_spec.harmony import ChordReading, KeySpec, chord_scale, name_pc
from scripts.music_spec.meter import Metre, hyper_weight
from scripts.music_symbolic.accomp import PNote, chord_spans, clashes

WALK_RANGE = (28, 48)          # E1 .. C3
SUPPORTED_METERS = {"blues_shuffle": ("4/4",), "jazz_swing": ("4/4",), "soul_jazz_riff": ("4/4",)}
BASS_VEL = 80


@dataclass(frozen=True)
class DrumHit:
    onset_q: float
    kind: str
    vel: int = 100

    def __iter__(self):
        return iter((self.onset_q, self.kind, self.vel))


@dataclass(frozen=True)
class Ctx:
    """One chord inside one bar: the one argument every pattern function takes. The fields after `end_q` carry what
    some patterns need besides the plan's list: the bar's start, the declared key and the style (chord scales), the
    melody sounding over the song (comping keeps clear of it), the part's previous pitches (voice leading), the
    draft's riff, and whether this is the song's last bar."""
    reading: ChordReading
    next_reading: ChordReading | None
    metre: Metre
    bar_index: int
    hyper: float
    lo: int
    hi: int
    start_q: float
    end_q: float
    bar_q: float = 0.0
    key: KeySpec | None = None
    style: object = None
    melody: tuple = ()               # ((onset, pitch, dur), ...) of the vocal and the instrumental melody
    prev: tuple = ()                 # the part's last sounding pitches (low to high)
    riff: str | None = None
    final: bool = False
    after_reading: ChordReading | None = None    # the chord of the piece after the next one


# ---------------------------------------------------------------- helpers
def _near(pc: int, prev: int | None, lo: int, hi: int, home: int | None = None) -> int:
    """Pitch class `pc` inside [lo, hi], nearest `prev` (else nearest `home`, else the lowest)."""
    cands = [p for p in range(lo, hi + 1) if p % 12 == pc % 12]
    if not cands:
        raise ValueError(f"pitch class {pc} has no pitch in {lo}..{hi}")
    ref = prev if prev is not None else home
    if ref is None:
        return cands[0]
    return min(cands, key=lambda p: (abs(p - ref), p))


_SCALES: dict = {}


def scale_tones(reading: ChordReading, key: KeySpec, style) -> frozenset[int]:
    """The reading's chord-scale tones without its avoid notes (harmony.chord_scale), cached."""
    k = (reading, str(key), getattr(style, "name", None))
    if k not in _SCALES:
        avail, avoid = chord_scale(reading, key, style)
        _SCALES[k] = frozenset(avail - avoid)
    return _SCALES[k]


def _withheld(reading: ChordReading, key: KeySpec | None) -> int | None:
    """The key's leading note, when the pattern may not add it: it pulls home, so only a dominant gets it from us.
    A chord that writes it keeps it."""
    if key is None or reading.function == "D":
        return None
    pc = (name_pc(key.tonic) - 1) % 12
    return None if pc in reading.pcs else pc


def _beat_onsets(ctx: Ctx) -> list[float]:
    """The piece's start, then every beat start of the bar inside the piece."""
    out = [ctx.start_q]
    for b in _beat_starts(ctx.metre):
        t = ctx.bar_q + float(b)
        if ctx.start_q + 1e-9 < t < ctx.end_q - 1e-9:
            out.append(t)
    return out


def _beat_starts(m: Metre) -> list:
    out, acc = [], 0
    for x in m.beat_quarters:
        out.append(acc)
        acc += x
    return out


# ---------------------------------------------------------------- walking bass
HOME_BASS = 39                 # the home chord's bass is the one nearest this: A1 .. G#2, E2 in E, G2 in G


def _is_home(reading: ChordReading) -> bool:
    """The local key's tonic chord in root position."""
    return reading.function == "T" and reading.degree == 1 and not reading.alteration and not reading.inversion


def _bass_of(reading: ChordReading, prev: int | None, lo: int, hi: int) -> int:
    """The chord's bass: nearest `prev`, except the home chord in root position, which keeps one octave wherever
    the line comes from, so that two harmonisations of a tune arrive at the same note."""
    pc = name_pc(reading.bass)
    if _is_home(reading):
        return _near(pc, None, lo, hi, home=HOME_BASS)
    return _near(pc, prev, lo, hi, home=36)


def _downbeat(reading: ChordReading, after: ChordReading | None, prev: int | None, lo: int, hi: int) -> int:
    """The bass a piece starts on: _bass_of, but a chord held into the home chord takes home's octave already."""
    held = after is not None and after.bass == reading.bass and _is_home(after)
    return _bass_of(after if held else reading, prev, lo, hi)


def walking_bass(ctx: Ctx) -> list[PNote]:
    """Quarters: beat 1 the reading's bass; the middle beats chord tones or chord-scale steps on a line toward the
    last beat; the last beat of the piece a chromatic or diatonic approach (at most two semitones) to the next
    chord's bass; range E1-C3. The song's last bar: the bass held."""
    lo, hi = ctx.lo, ctx.hi
    prev = ctx.prev[-1] if ctx.prev else None
    p0 = _downbeat(ctx.reading, ctx.next_reading, prev, lo, hi)
    if ctx.final:
        return [PNote(ctx.start_q, p0, ctx.end_q - ctx.start_q, BASS_VEL, "LH", "final")]
    beats = _beat_onsets(ctx)
    line = [p0]
    if len(beats) >= 2:
        nxt = ctx.next_reading or ctx.reading
        target = _downbeat(nxt, ctx.after_reading, p0, lo, hi)   # the very note the next piece will start on
        scale = scale_tones(ctx.reading, ctx.key, ctx.style) if ctx.key is not None else frozenset(ctx.reading.pcs)
        leading = _withheld(ctx.reading, ctx.key)
        scale = scale - {leading}
        n = len(beats)
        middle = []
        # a chord held into itself: the line dips to the fifth below (or climbs, at the bottom of the range)
        # instead of circling the root
        bulge = 0 if abs(target - p0) > 2 else (-5 if p0 - 5 >= lo else 5)
        for k in range(1, n - 1):
            aim = p0 + (target - p0) * k / (n - 1) + bulge * (1 if 0 < k < n - 1 else 0)
            last = (line + middle)[-1]
            cands = [p for p in range(lo, hi + 1) if p % 12 in scale and p != last]
            middle.append(min(cands, key=lambda p: (abs(p - aim) + (0 if p % 12 in ctx.reading.pcs else 0.75), p)))
        last = (line + middle)[-1]
        options = [target - 1, target + 1] + [target + d for d in (-2, 2) if (target + d) % 12 in scale]
        options = [p for p in options if lo <= p <= hi and p != last and p % 12 != leading] or [target]
        approach = min(options, key=lambda p: (abs(p - last), abs(p - target), p))
        line += middle + [approach]
    out = []
    for i, t in enumerate(beats):
        end = beats[i + 1] if i + 1 < len(beats) else ctx.end_q
        out.append(PNote(t, line[i], end - t, BASS_VEL, "LH", "walk"))
    return out


# ---------------------------------------------------------------- boogie bass
BOOGIE_RANGE = (28, 52)        # the root E1..E2, its octave at most E3
BOOGIE_FIGURE = (0, 7, 9, 10, 12, 10, 9, 7)   # root, 5, 6, b7, octave, b7, 6, 5 in eighths, from the chord's start
BOOGIE_PCS = frozenset({0, 7, 9, 10})


def boogie_bass(ctx: Ctx) -> list[PNote]:
    """The root-5-6-b7 figure per chord in (straight-written) eighths, started again at every chord; the swing is
    the feel's. The song's last bar: the root held."""
    lo, hi = ctx.lo, ctx.hi
    root = _near(name_pc(ctx.reading.root), None, lo, hi - 12, home=lo + 5)
    if ctx.final:
        return [PNote(ctx.start_q, root, ctx.end_q - ctx.start_q, BASS_VEL, "LH", "final")]
    out = []
    j, t = 0, ctx.start_q
    while t < ctx.end_q - 1e-9:
        d = min(0.5, ctx.end_q - t)
        out.append(PNote(t, root + BOOGIE_FIGURE[j % len(BOOGIE_FIGURE)], d, BASS_VEL, "LH", "boogie"))
        j += 1
        t = ctx.start_q + 0.5 * j
    return out


# ---------------------------------------------------------------- riff / ostinato
RIFF_BASS = (28, 52)
_DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}
RIFF_MAX_SLOTS = 8             # eighths in a 4/4 bar (the textures with riffs are 4/4)


def parse_riff(text: str) -> list[list[tuple[int, int] | None]]:
    """"1 b3 4 5 | b7 5 4 b3" -> one list per bar of (degree, alteration) per eighth slot, None for a rest ("-").
    Degrees 1-13 above the chord root (8 the octave, 9 = 2 an octave up), any number of b or # before. One or two
    bars, at most RIFF_MAX_SLOTS slots a bar; a bar with fewer slots rests for the rest of the bar. The notes span at
    most an octave (every root must find a place in the bass register)."""
    import re
    bars = [b.split() for b in str(text).split("|")]
    if not 1 <= len(bars) <= 2 or any(not b for b in bars):
        raise ValueError(f"riff {text!r}: one or two bars of slots separated by |, e.g. '1 b3 4 5 | b7 5 4 b3'")
    out = []
    for b in bars:
        if len(b) > RIFF_MAX_SLOTS:
            raise ValueError(f"riff {text!r}: {len(b)} slots in a bar, at most {RIFF_MAX_SLOTS} (eighths of 4/4)")
        row = []
        for tok in b:
            if tok == "-":
                row.append(None)
                continue
            m = re.fullmatch(r"([b#]*)(\d{1,2})", tok)
            if not m or not 1 <= int(m.group(2)) <= 13:
                raise ValueError(f"riff {text!r}: slot {tok!r} is not a degree 1-13 with optional b/# or '-'")
            row.append((int(m.group(2)), m.group(1).count("#") - m.group(1).count("b")))
        out.append(row)
    ivs = [riff_interval(x) for b in out for x in b if x is not None]
    if not ivs:
        raise ValueError(f"riff {text!r}: no note, only rests")
    if max(ivs) - min(ivs) > 12:
        raise ValueError(f"riff {text!r}: spans {max(ivs) - min(ivs)} semitones; at most an octave, so every chord "
                         f"root finds a place in the bass register")
    return out


def riff_interval(slot: tuple[int, int]) -> int:
    d, alt = slot
    return _DEGREE[(d - 1) % 7 + 1] + 12 * ((d - 1) // 7) + alt


def riff_part(ctx: Ctx, figure: str, register: tuple[int, int], role: str = "riff_bass", hand: str = "LH",
              vel: int = BASS_VEL) -> list[PNote]:
    """The figure's bar (bar index modulo the figure's length) on the eighths of this piece, translated onto the
    chord's root: the same intervals over every root (transposition is translation). The root sits where the whole
    figure fits the register, nearest its middle. The song's last bar: the root held."""
    bars = parse_riff(figure)
    ivs = [riff_interval(x) for b in bars for x in b if x is not None]
    lo, hi = register
    home = (lo + hi - max(ivs) - min(ivs)) // 2
    root = _near(name_pc(ctx.reading.root), None, lo - min(ivs), hi - max(ivs), home=home)
    if ctx.final:
        return [PNote(ctx.start_q, root, ctx.end_q - ctx.start_q, vel, hand, "final")]
    row = bars[ctx.bar_index % len(bars)]
    out = []
    for j, slot in enumerate(row):
        t = ctx.bar_q + 0.5 * j
        if slot is None or not ctx.start_q - 1e-9 <= t < ctx.end_q - 1e-9:
            continue
        out.append(PNote(t, root + riff_interval(slot), min(0.5, ctx.end_q - t), vel, hand, role))
    return out


def riff_bass(ctx: Ctx) -> list[PNote]:
    return riff_part(ctx, ctx.riff, RIFF_BASS)


def riff_keys(ctx: Ctx) -> list[PNote]:
    """The piano doubles the riff an octave above the bass."""
    return [PNote(n.onset, n.pitch + 12, n.dur, 72, "RH", "riff_keys" if n.role == "riff_bass" else n.role)
            for n in riff_part(ctx, ctx.riff, RIFF_BASS)]


# ---------------------------------------------------------------- comping: rootless voicings
COMP_RANGE = (48, 72)          # C3 .. C5
COMP_VEL, COMP_ACCENT = 80, 100   # on the beat; the off-beat hits and the anticipations are accented
CHARLESTON = (0.0, 1.5)        # beat 1 and the and of 2 (bar-relative quarters)
_TENSION_ORDER = (2, 9, 6, 5, 1, 3, 8)   # fill order of the chord scale's available tensions: 9, 13, #11, 11 ...


def _guide_tones(rel: frozenset) -> list[int]:
    """Third (or the sus tone) and seventh (or the sixth of a 6 chord, the diminished seventh), as intervals."""
    third = next((x for x in (4, 3, 5, 2) if x in rel), None)
    seventh = next((x for x in (10, 11, 9) if x in rel and x != third), None)
    return [x for x in (third, seventh) if x is not None]


def _altered_fifth(rel: frozenset) -> int | None:
    """A diminished or augmented fifth that stands for the fifth (m7b5, dim, aug): no perfect fifth beside it and
    not a #11 over a chord that has its fifth."""
    if 7 in rel:
        return None
    if 6 in rel and 3 in rel:
        return 6
    if 8 in rel and 4 in rel and 10 not in rel:
        return 8
    return None


def written_tensions(reading: ChordReading) -> frozenset[int]:
    """The pitch classes the symbol writes beyond root, third, fifth and seventh: b9, 9, #9, 11, #11, b13, 13."""
    root = name_pc(reading.root)
    rel = frozenset((pc - root) % 12 for pc in reading.pcs)
    core = {0, 7, *_guide_tones(rel)}
    alt5 = _altered_fifth(rel)
    if alt5 is not None:
        core.add(alt5)
    return frozenset((root + x) % 12 for x in rel - core)


def rubs(reading: ChordReading) -> frozenset[int]:
    """The chord's guide tones (pitch classes) that may sit a major seventh under the tension the melody sings: the
    idiomatic jazz and blues rubs, which keep the guide tones (slice-4 fix round 1 ruling: b7 under 13): a dominant's
    b7 under its 13th, a dominant's major 3rd under its #9, a minor chord's b3 under its 9th. Every comp texture here
    is jazz, blues or modal soul-jazz, so the comp always allows them."""
    root = name_pc(reading.root)
    rel = {(pc - root) % 12 for pc in reading.pcs}
    out = set()
    if 10 in rel and 4 in rel:
        out |= {(root + 10) % 12, (root + 4) % 12}
    if 3 in rel and 4 not in rel:
        out.add((root + 3) % 12)
    return frozenset(out)


def _forbidden(p: int, melody_pitches, rub: frozenset = frozenset()) -> bool:
    """A comp pitch that clashes with a melody note (accomp.clashes: semitone, major seventh, minor ninth) or
    doubles its pitch class an octave or less below it. Exempt: a pitch class in `rub` (see rubs) a major seventh,
    or that plus an octave, under a melody note."""
    if p % 12 in rub:
        melody_pitches = [m for m in melody_pitches if m - p not in (11, 23)]
    return clashes(p, melody_pitches) or any(p % 12 == m % 12 and 0 <= m - p <= 12 for m in melody_pitches)


def _place(pcs: list[int], lo: int, hi: int, prev, melody: tuple, rub: frozenset = frozenset()
           ) -> tuple[int, list[int]]:
    """(level, voicing): the pitch classes placed in [lo, hi], each clear of the melody (a pitch class with no clear
    place is left out). Level 0: within an octave with no minor second inside; 1: within a tenth; 2: anything.
    Least total movement from `prev`, else centred on middle C; under the melody when it can be."""
    import itertools
    options = [c for c in ([p for p in range(lo, hi + 1) if p % 12 == pc and not _forbidden(p, melody, rub)]
                           for pc in pcs) if c]
    if not options:
        return 0, []
    top = min(melody) if melody else hi + 1
    combos = [sorted(c) for c in itertools.product(*options) if len(set(c)) == len(c)]
    for level, ok in enumerate((lambda v: v[-1] - v[0] <= 12 and all(b - a > 1 for a, b in zip(v, v[1:])),
                                lambda v: v[-1] - v[0] <= 16, lambda v: True)):
        pool = [v for v in combos if ok(v)]
        if pool:
            break
    best = None
    for v in pool:
        cost = 0.3 * max(0, v[-1] - v[0] - 9) + 3.0 * sum(1 for a, b in zip(v, v[1:]) if b - a == 1)
        cost += 4.0 * sum(1 for p in v if p > top)
        if prev:
            cost += sum(min(abs(p - q) for q in prev) for p in v)
        else:
            cost += abs((v[0] + v[-1]) / 2 - 60)
        if best is None or (cost, v) < best:
            best = (cost, v)
    return level, best[1]


def rootless_voicing(reading: ChordReading, key: KeySpec, style, lo: int = 48, hi: int = 72,
                     prev: list[int] | None = None, melody: tuple = ()) -> list[int]:
    """Third, seventh and every written tension (the altered fifth of a m7b5, dim or aug chord too), then the
    chord scale's available tensions up to four notes, each only if the voicing stays as close (see _place); no
    root, no perfect fifth. Placed nearest `prev`, else centred. A pitch class with no place clear of `melody`
    (pitches sounding with the chord) is left out: the melody carries it when it sings it."""
    root = name_pc(reading.root)
    rel = frozenset((pc - root) % 12 for pc in reading.pcs)
    ivs = _guide_tones(rel)
    alt5 = _altered_fifth(rel)
    if alt5 is not None:
        ivs.append(alt5)
    ivs += sorted(((pc - root) % 12 for pc in written_tensions(reading)), key=lambda x: _TENSION_ORDER.index(x)
                  if x in _TENSION_ORDER else 99)
    prev = sorted(prev) if prev else None
    rub = rubs(reading)
    level, best = _place([(root + x) % 12 for x in ivs], lo, hi, prev, melody, rub)
    if len(ivs) < 4 and key is not None:
        scale = scale_tones(reading, key, style) - {_withheld(reading, key)}
        for x in _TENSION_ORDER:
            if len(ivs) >= 4:
                break
            if (root + x) % 12 not in scale or x in ivs or x in rel:
                continue
            lv, v = _place([(root + y) % 12 for y in ivs + [x]], lo, hi, prev, melody, rub)
            if lv <= level and len(v) > len(best):
                ivs.append(x)
                level, best = lv, v
    return best


def style_of(song):
    from scripts.music_spec.styles import get_style
    return get_style(song.spec.style)


def _sounding(melody: tuple, a: float, b: float) -> list[int]:
    return [p for t, p, d in melody if t < b - 1e-9 and t + d > a + 1e-9]


def comp(ctx: Ctx, rhythm: str = "charleston") -> list[PNote]:
    """Rootless voicings on the Charleston rhythm (beat 1 and the and of 2, and the start of a chord that changes
    mid-bar). rhythm "anticipate": the same, and on a weak bar (hypermetric weight under 1) whose last chord moves
    to another at the barline, the next chord on the and of 4, tied over the barline (role comp_ant). The song's
    last bar: the chord held. Register C3-C5; clear of the melody (accomp.clashes, no doubling under it)."""
    if rhythm not in ("charleston", "anticipate"):
        raise ValueError(f"comp rhythm {rhythm!r}: charleston or anticipate")
    lo, hi = ctx.lo, ctx.hi
    prev = list(ctx.prev) or None
    if ctx.final:
        v = rootless_voicing(ctx.reading, ctx.key, ctx.style, lo, hi, prev,
                             tuple(_sounding(ctx.melody, ctx.start_q, ctx.end_q)))
        return [PNote(ctx.start_q, p, ctx.end_q - ctx.start_q, COMP_VEL, "RH", "comp") for p in v]
    bar_end = ctx.bar_q + float(ctx.metre.bar_quarters)
    ant = (rhythm == "anticipate" and ctx.next_reading is not None and ctx.hyper < 1
           and abs(ctx.end_q - bar_end) < 1e-9 and ctx.next_reading.symbol != ctx.reading.symbol
           and ctx.end_q - 0.5 > ctx.start_q + 1e-9)
    hits = sorted({ctx.start_q} | {ctx.bar_q + x for x in CHARLESTON if ctx.start_q - 1e-9 <= ctx.bar_q + x
                                    < ctx.end_q - 1e-9})
    stop = ctx.end_q - 0.5 if ant else ctx.end_q
    hits = [t for t in hits if t < stop - 1e-9]
    out = []
    for i, t in enumerate(hits):
        end = min(hits[i + 1] if i + 1 < len(hits) else stop, t + 1.0, stop)
        v = rootless_voicing(ctx.reading, ctx.key, ctx.style, lo, hi, prev, tuple(_sounding(ctx.melody, t, end)))
        vel = COMP_VEL if ctx.metre.is_beat(t - ctx.bar_q) else COMP_ACCENT
        out += [PNote(t, p, end - t, vel, "RH", "comp") for p in v]
        prev = v or prev
    if ant:
        t = ctx.end_q - 0.5
        v = rootless_voicing(ctx.next_reading, ctx.key, ctx.style, lo, hi, prev,
                             tuple(_sounding(ctx.melody, t, t + 1.0)))
        out += [PNote(t, p, 1.0, COMP_ACCENT, "RH", "comp_ant") for p in v]
    return out


# ---------------------------------------------------------------- drum kits
# Bar-relative positions (quarters) and velocities per voice, 4/4. Accents are velocities only: the backbeat snare
# 110, a ghost snare 30, everything else as listed (design, *Patterns*, Accents).
BACKBEAT_SNARE, GHOST = 110, 30
_EIGHTHS = tuple(x / 2 for x in range(8))
KIT_PATTERNS = {
    "backbeat": {"kick": {0.0: 100, 2.0: 100}, "snare": {1.0: BACKBEAT_SNARE, 3.0: BACKBEAT_SNARE},
                 "hat": dict.fromkeys(_EIGHTHS, 70)},
    # the shuffle's hats are written as straight eighths: the feel swings them
    "shuffle": {"kick": {0.0: 100, 2.0: 100}, "snare": {1.0: BACKBEAT_SNARE, 3.0: BACKBEAT_SNARE},
                "hat": dict.fromkeys(_EIGHTHS, 70)},
    # spang-a-lang: ride on 1, 2, the and of 2, 3, 4, the and of 4 (the skip notes softer); pedal hat on 2 and 4
    "jazz_ride": {"ride": {0.0: 90, 1.0: 90, 1.5: 70, 2.0: 90, 3.0: 90, 3.5: 70}, "hat": {1.0: 80, 3.0: 80}},
    # straight eighths, kick on 1 and the and of 3, backbeat with ghost snares on the ands of 2 and 4
    "soul_jazz": {"kick": {0.0: 100, 2.5: 100}, "snare": {1.0: BACKBEAT_SNARE, 3.0: BACKBEAT_SNARE, 1.5: GHOST,
                                                          3.5: GHOST},
                  "hat": dict.fromkeys(_EIGHTHS, 70)},
}
RIDE_POSITIONS = tuple(KIT_PATTERNS["jazz_ride"]["ride"])


def _kit(ctx: Ctx, name: str) -> list[DrumHit]:
    """The kit's hits inside this piece of the bar; the song's last bar: one kick and cymbal (ride or hat) on the
    downbeat."""
    pat = KIT_PATTERNS[name]
    if ctx.final:
        if abs(ctx.start_q - ctx.bar_q) > 1e-9:
            return []
        cym = "ride" if "ride" in pat else "hat"
        return [DrumHit(ctx.bar_q, "kick", 100), DrumHit(ctx.bar_q, cym, 90)]
    out = []
    for kind, where in pat.items():
        for pos, vel in where.items():
            t = ctx.bar_q + pos
            if ctx.start_q - 1e-9 <= t < ctx.end_q - 1e-9:
                out.append(DrumHit(t, kind, vel))
    return out


def kit_backbeat(ctx: Ctx) -> list[DrumHit]:
    return _kit(ctx, "backbeat")


def kit_shuffle(ctx: Ctx) -> list[DrumHit]:
    return _kit(ctx, "shuffle")


def kit_jazz_ride(ctx: Ctx) -> list[DrumHit]:
    return _kit(ctx, "jazz_ride")


def kit_soul_jazz(ctx: Ctx) -> list[DrumHit]:
    return _kit(ctx, "soul_jazz")


# ---------------------------------------------------------------- textures
def _comp_anticipate(ctx: Ctx) -> list[PNote]:
    return comp(ctx, "anticipate")


TEXTURES: dict[str, dict[str, Callable[[Ctx], list]]] = {   # texture -> part -> pattern
    "blues_shuffle": {"bass": boogie_bass, "comp": comp, "drums": kit_shuffle},
    "jazz_swing": {"bass": walking_bass, "comp": comp, "drums": kit_jazz_ride},
    "soul_jazz_riff": {"bass": riff_bass, "riff_keys": riff_keys, "comp": _comp_anticipate, "drums": kit_soul_jazz},
}
REGISTERS: dict[str, dict[str, tuple[int, int]]] = {   # texture -> part -> (lo, hi) its Ctx carries
    "blues_shuffle": {"bass": BOOGIE_RANGE, "comp": COMP_RANGE},  # drums need no register
    "jazz_swing": {"bass": WALK_RANGE, "comp": COMP_RANGE},
    "soul_jazz_riff": {"bass": RIFF_BASS, "riff_keys": RIFF_BASS, "comp": COMP_RANGE},
}


def readings_by_time(song) -> Callable[[float], ChordReading]:
    """t -> the reading of the chord sounding at t (the first chord also covers any time before it)."""
    rs = song.spec.readings()
    pairs = list(zip(song.spec.chords, rs))

    def at(t: float) -> ChordReading:
        cur = pairs[0][1]
        for c, r in pairs:
            if c.time <= t + 1e-9:
                cur = r
            else:
                break
        return cur
    return at


def check_meters(song, texture: str) -> None:
    if texture not in SUPPORTED_METERS:
        raise ValueError(f"unknown texture {texture!r}; the pattern engine has {sorted(SUPPORTED_METERS)}")
    ok = SUPPORTED_METERS[texture]
    for b0, _, (n, d) in song.spec.bars:
        if f"{n}/{d}" not in ok:
            raise ValueError(f"texture {texture!r} supports {', '.join(ok)}; the bar at {b0:g} quarters is in "
                             f"{n}/{d}")


def melody_of(song) -> tuple:
    return tuple(sorted([(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"] + list(song.rh_melody)))


def contexts(song, texture: str, part: str | None = None) -> list[Ctx]:
    """One Ctx per chord per bar, in time order (prev left empty: render fills it part by part)."""
    from scripts.music_spec.styles import get_style
    check_meters(song, texture)
    lo, hi = REGISTERS.get(texture, {}).get(part, WALK_RANGE)
    at = readings_by_time(song)
    spans = chord_spans(song.chords, song.end_q)
    style = get_style(song.spec.style)
    melody = melody_of(song)
    riff = getattr(song.spec, "riff", None) or getattr(style, "default_riff", None)
    last_bar = song.spec.bars[-1][0]
    # the hypermeter counts from the draft's first bar, not the intro build_song adds (final review M2): the
    # strong bars are the vocal's phrase starts
    intro_bars = sum(1 for b in song.spec.bars if b[0] < (song.form or {}).get("intro_quarters", 0.0) - 1e-9)
    out = []
    for i, (b0, blen, (n, d)) in enumerate(song.spec.bars):
        m = Metre(f"{n}/{d}")
        for s, e, _c in spans:
            a, b = max(s, b0), min(e, b0 + blen)
            if b <= a + 1e-9:
                continue
            nxt = at(b) if b < song.end_q - 1e-9 else None
            out.append(Ctx(at(a), nxt, m, i, hyper_weight(i - intro_bars), lo, hi, a, b, b0, song.spec.key_at(a), style, melody,
                           (), riff, abs(b0 - last_bar) < 1e-9))
    return [replace(c, after_reading=n.next_reading) for c, n in zip(out, out[1:])] + out[-1:]


def render(song, texture: str) -> tuple[list[PNote], list[DrumHit]]:
    """The texture's parts over the song: (notes sorted by onset and pitch, drum hits sorted by onset). The
    instrumental melody (YuE2 "Ins" or the quoted intro) is played as written by the right hand."""
    check_meters(song, texture)
    if texture not in TEXTURES:
        raise ValueError(f"unknown texture {texture!r}; the pattern engine has {sorted(TEXTURES)}")
    notes = [PNote(t, p, d, 58, "RH", "melody") for t, p, d in song.rh_melody]
    hits: list[DrumHit] = []
    for part, fn in TEXTURES[texture].items():
        for x in play(song, texture, part, fn):
            (hits if isinstance(x, DrumHit) else notes).append(x)
    notes = _drop_tied(notes)
    return sorted(notes, key=lambda n: (n.onset, n.pitch)), sorted(hits, key=lambda h: (h.onset_q, h.kind))


def play(song, texture: str, part: str, fn: Callable[[Ctx], list]) -> list:
    """One part over the song: `fn` on every piece in time order, each Ctx carrying the pitches the part sounded
    last (voice leading from chord to chord)."""
    prev: tuple = ()
    made: list = []
    for c in contexts(song, texture, part):
        got = fn(Ctx(**{**c.__dict__, "prev": prev}))
        made += got
        pitched = [x for x in got if isinstance(x, PNote)]
        if pitched:
            t_last = max(x.onset for x in pitched)
            prev = tuple(sorted(x.pitch for x in pitched if abs(x.onset - t_last) < 1e-9))
    return made


def _drop_tied(notes: list[PNote]) -> list[PNote]:
    """A note struck again while the same pitch of the same role still sounds (an anticipation tied over the
    barline): the later strike is dropped."""
    out: list[PNote] = []
    sounding: dict = {}
    for n in sorted(notes, key=lambda n: (n.onset, n.pitch)):
        k = ("comp" if n.role.startswith("comp") else n.role, n.pitch)
        held = sounding.get(k)
        if held is not None and held.onset < n.onset - 1e-9 and n.onset < held.onset + held.dur - 1e-9:
            continue
        sounding[k] = n
        out.append(n)
    return out


# ---------------------------------------------------------------- rules
def walking_rules(song, notes: list[PNote]) -> dict:
    """bass_on_beat1_share: bars (the last excepted) whose downbeat walking note is the reading's bass;
    beat4_approach_share: last-beat notes of a bar within two semitones of the next downbeat's bass;
    bass_out_of_range: walking notes outside E1-C3."""
    at = readings_by_time(song)
    walk = sorted([n for n in notes if n.role in ("walk", "final") and n.hand == "LH"], key=lambda n: n.onset)
    by_onset = {round(n.onset, 6): n for n in walk}
    bars = song.spec.bars[:-1]
    on1 = sum(1 for b0, _, _ in bars if (x := by_onset.get(round(b0, 6))) is not None
              and x.pitch % 12 == name_pc(at(b0).bass))
    four = ok4 = 0
    for b0, blen, _ in bars:
        x, y = by_onset.get(round(b0 + blen - 1, 6)), by_onset.get(round(b0 + blen, 6))
        if x is None or y is None:
            continue
        four += 1
        ok4 += abs(y.pitch - x.pitch) <= 2 and y.pitch % 12 == name_pc(at(b0 + blen).bass)
    lo, hi = WALK_RANGE
    return {"walk_notes": len(walk), "bass_on_beat1_share": on1 / max(len(bars), 1),
            "beat4_approach_share": ok4 / max(four, 1),
            "bass_out_of_range": sum(1 for n in walk if not lo <= n.pitch <= hi)}


def boogie_rules(song, notes: list[PNote]) -> dict:
    """boogie_pattern_share: boogie notes that are the root, fifth, sixth or flat seventh of their chord;
    boogie_chord_clashes: boogie notes that are no tone of their chord and lie a semitone from one (the fixed b7
    under a maj7 chord, the 5 under a b5), the figure's own 6 against the b7 excepted (final review I2)."""
    at = readings_by_time(song)
    body = [n for n in notes if n.role == "boogie"]
    ok = sum(1 for n in body if (n.pitch - name_pc(at(n.onset).root)) % 12 in BOOGIE_PCS)
    bad = 0
    for n in body:
        r = at(n.onset)
        pcs, x = set(r.pcs), (n.pitch - name_pc(r.root)) % 12
        if n.pitch % 12 not in pcs and x != 9 and {(n.pitch + 1) % 12, (n.pitch - 1) % 12} & pcs:
            bad += 1
    return {"boogie_notes": len(body), "boogie_pattern_share": ok / max(len(body), 1), "boogie_chord_clashes": bad,
            "boogie_out_of_range": sum(1 for n in body if not BOOGIE_RANGE[0] <= n.pitch <= BOOGIE_RANGE[1])}


def riff_rules(song, notes: list[PNote], figure: str) -> dict:
    """riff_translation_exact: the share of riff pieces (one chord in one bar) whose notes are the figure's slots in
    that piece, at the figure's intervals above one pitch of the chord's root."""
    at = readings_by_time(song)
    bars = parse_riff(figure)
    body = [n for n in notes if n.role == "riff_bass"]
    pieces: dict = {}
    for n in body:
        b = song.spec.bar_at(n.onset)
        pieces.setdefault((b[0], name_pc(at(n.onset).root), at(n.onset).symbol), []).append(n)
    ok = 0
    for (b0, root_pc, _), ns in pieces.items():
        k = song.spec.bars.index(song.spec.bar_at(b0))
        row = bars[k % len(bars)]
        want = {}
        for n in ns:
            j = round((n.onset - b0) / 0.5)
            slot = row[j] if 0 <= j < len(row) and abs(n.onset - b0 - 0.5 * j) < 1e-9 else None
            want[id(n)] = None if slot is None else riff_interval(slot)
        roots = {n.pitch - want[id(n)] for n in ns if want[id(n)] is not None}
        ok += all(v is not None for v in want.values()) and len(roots) == 1 and roots.pop() % 12 == root_pc
    return {"riff_pieces": len(pieces), "riff_translation_exact": ok / max(len(pieces), 1)}


def _contradicted(x: int, reading: ChordReading, sung_pcs) -> bool:
    """True when the melody sings a semitone neighbour of the written tension x that is not in the chord's own
    pitch set (reading.pcs: its chord tones and written tensions): the natural 9 over a written b9, 13 over b13, 11
    over #11, the major third over Cm11, the b7 over Cmaj13. Such a tension is a failure, never "blocked" (final
    re-review N1, review I1); only a sung chord tone or the chord's own tension blocks it."""
    own = {pc % 12 for pc in reading.pcs}
    return any((p - x) % 12 in (1, 11) and p % 12 not in own for p in sung_pcs)


def comp_rules(song, notes: list[PNote]) -> dict:
    """written_tensions_sounded: over the chord spans the comp plays in, the share of the symbols' written tensions
    sounded by the comp (an anticipation counts for the chord it anticipates) or by the melody, of those that had a
    place: a tension with no place in C3-C5 clear of the melody at any of the span's comp hits (the melody sings its
    semitone neighbour) is counted in written_tensions_blocked instead (final fix wave);
    guide_tones_missing: comp hits (one onset) whose chord's third or seventh (_guide_tones) neither the comp nor
    the melody sounding over the hit plays (a comp note tied into the hit counts), though it had a place in C3-C5
    clear of that melody (slice-4 fix round 1 ruling); guide_tones_blocked: hits whose missing guide tone had no
    clear place (the melody moves through its semitone neighbours during the hit, e.g. a blues line singing b3 and
    4 over I7), reported, not a gate;
    comp_clashes: comp notes against the melody (accomp.clashes or a doubling an octave or less under it; a guide
    tone a major seventh under the melody's 9th, #9 or 13th exempt, see rubs);
    comp_out_of_range: outside C3-C5."""
    melody = melody_of(song)
    spans = chord_spans(song.chords, song.end_q)
    body = [n for n in notes if n.role in ("comp", "comp_ant")]
    at = readings_by_time(song)

    def reading_of(n):
        return at(n.onset + 0.5 if n.role == "comp_ant" else n.onset)

    def placeable(pc, sung, rub) -> bool:
        return any(p % 12 == pc and not _forbidden(p, sung, rub) for p in range(COMP_RANGE[0], COMP_RANGE[1] + 1))

    hits: dict = {}
    for n in body:
        hits.setdefault((n.onset, n.role), []).append(n)
    hit_sung = {k: _sounding(melody, k[0], k[0] + max(n.dur for n in ns)) for k, ns in hits.items()}
    by_span: dict = {}
    for k, ns in hits.items():
        t = k[0] + 0.5 if k[1] == "comp_ant" else k[0]
        i = next(i for i, (s, e, _) in enumerate(spans) if s - 1e-9 <= t < e - 1e-9 or i == len(spans) - 1)
        pcs, keys = by_span.setdefault(i, (set(), []))
        pcs.update(n.pitch % 12 for n in ns)
        keys.append(k)
    want = got = t_blocked = 0
    for i, (pcs, keys) in by_span.items():
        s, e, _ = spans[i]
        r = at(s)
        w = written_tensions(r)
        sung = {p % 12 for p in _sounding(melody, s, e)}
        lack = w - pcs - sung
        stuck = {x for x in lack if not any(placeable(x, hit_sung[k], rubs(r)) for k in keys)
                 and not _contradicted(x, r, sung | {p % 12 for k in keys for p in hit_sung[k]})}
        t_blocked += len(stuck)
        want += len(w) - len(stuck)
        got += len(w & (pcs | sung))
    bad = sum(1 for n in body if _forbidden(n.pitch, _sounding(melody, n.onset, n.onset + n.dur),
                                            rubs(reading_of(n))))
    missing = blocked = 0
    for k, ns in hits.items():
        t = k[0]
        r = reading_of(ns[0])
        root = name_pc(r.root)
        guides = {(root + x) % 12 for x in _guide_tones(frozenset((pc - root) % 12 for pc in r.pcs))}
        sung = hit_sung[k]
        held = {n.pitch % 12 for n in body if n.onset < t - 1e-9 and n.onset + n.dur > t + 1e-9}   # a tied anticipation
        lack = guides - {n.pitch % 12 for n in ns} - held - {p % 12 for p in sung}
        free = {g for g in lack if placeable(g, sung, rubs(r))}
        missing += bool(free)
        blocked += bool(lack) and not free
    return {"comp_notes": len(body), "comp_spans": len(by_span), "comp_hits": len(hits),
            "written_tensions": want, "written_tensions_sounded": got / want if want else 1.0,
            "written_tensions_blocked": t_blocked,
            "guide_tones_missing": missing, "guide_tones_blocked": blocked, "comp_clashes": bad,
            "comp_out_of_range": sum(1 for n in body if not COMP_RANGE[0] <= n.pitch <= COMP_RANGE[1])}


def kit_rules(song, hits: list[DrumHit]) -> dict:
    """snare_on_2_4_share: beats 2 and 4 of every bar but the last that have a backbeat snare (velocity >= 100);
    ride_pattern_share: the spang-a-lang positions of every bar but the last that have a ride hit. Each is reported
    only for a kit that has that voice."""
    bars = song.spec.bars[:-1]
    out: dict = {"drum_hits": len(hits)}
    snares = {round(h.onset_q, 6) for h in hits if h.kind == "snare" and h.vel >= 100}
    rides = {round(h.onset_q, 6) for h in hits if h.kind == "ride"}
    if any(h.kind == "snare" for h in hits):
        want = [round(b0 + x, 6) for b0, _, _ in bars for x in (1.0, 3.0)]
        out["snare_on_2_4_share"] = sum(t in snares for t in want) / max(len(want), 1)
    if rides:
        want = [round(b0 + x, 6) for b0, _, _ in bars for x in RIDE_POSITIONS]
        out["ride_pattern_share"] = sum(t in rides for t in want) / max(len(want), 1)
    return out


THRESHOLDS = {"bass_on_beat1_share": (">=", 0.90), "beat4_approach_share": (">=", 0.80),
              "bass_out_of_range": ("==", 0), "boogie_pattern_share": ("==", 1.0),
              "boogie_out_of_range": ("==", 0), "boogie_chord_clashes": ("==", 0), "riff_translation_exact": ("==", 1.0),
              "written_tensions_sounded": ("==", 1.0), "guide_tones_missing": ("==", 0),
              "comp_clashes": ("==", 0), "comp_out_of_range": ("==", 0),
              "snare_on_2_4_share": ("==", 1.0), "ride_pattern_share": (">=", 0.95)}


def check_rules(song, notes: list[PNote], hits: list[DrumHit], texture: str) -> dict:
    """Numbers per rule for the texture's parts (like accomp.check_rules_electro)."""
    rules: dict = {"texture": texture, "notes": len(notes), "hits": len(hits)}
    roles = {n.role for n in notes}
    if "walk" in roles:
        rules.update(walking_rules(song, notes))
    if roles & {"comp", "comp_ant"}:
        rules.update(comp_rules(song, notes))
    if hits:
        rules.update(kit_rules(song, hits))
    if "boogie" in roles:
        rules.update(boogie_rules(song, notes))
    if "riff_bass" in roles:
        from scripts.music_spec.styles import get_style
        rules.update(riff_rules(song, notes, song.spec.riff or get_style(song.spec.style).default_riff))
    return rules


def rules_broken(rules: dict) -> list[str]:
    bad = []
    for k, (op, x) in THRESHOLDS.items():
        if k not in rules:
            continue
        v = rules[k]
        if (op == ">=" and v < x - 1e-12) or (op == "==" and v != x):
            bad.append(k)
    return bad
