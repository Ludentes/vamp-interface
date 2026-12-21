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

from dataclasses import dataclass, field
from typing import Callable

from scripts.music_spec.harmony import ChordReading, KeySpec, chord_scale, name_pc
from scripts.music_spec.meter import Metre, hyper_weight
from scripts.music_symbolic.accomp import PNote, chord_spans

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
def walking_bass(ctx: Ctx) -> list[PNote]:
    """Quarters: beat 1 the reading's bass; the middle beats chord tones or chord-scale steps on a line toward the
    last beat; the last beat of the piece a chromatic or diatonic approach (at most two semitones) to the next
    chord's bass; range E1-C3. The song's last bar: the bass held."""
    lo, hi = ctx.lo, ctx.hi
    prev = ctx.prev[-1] if ctx.prev else None
    p0 = _near(name_pc(ctx.reading.bass), prev, lo, hi, home=36)
    if ctx.final:
        return [PNote(ctx.start_q, p0, ctx.end_q - ctx.start_q, BASS_VEL, "LH", "final")]
    beats = _beat_onsets(ctx)
    line = [p0]
    if len(beats) >= 2:
        nxt = ctx.next_reading or ctx.reading
        target = _near(name_pc(nxt.bass), p0, lo, hi)
        scale = scale_tones(ctx.reading, ctx.key, ctx.style) if ctx.key is not None else frozenset(ctx.reading.pcs)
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
        options = [p for p in options if lo <= p <= hi and p != last] or [target]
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
    bars, at most RIFF_MAX_SLOTS slots a bar; a bar with fewer slots rests for the rest of the bar."""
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


# ---------------------------------------------------------------- textures
TEXTURES: dict[str, dict[str, Callable[[Ctx], list]]] = {}
REGISTERS: dict[str, dict[str, tuple[int, int]]] = {   # texture -> part -> (lo, hi) its Ctx carries
    "blues_shuffle": {"bass": BOOGIE_RANGE},
    "jazz_swing": {"bass": WALK_RANGE},
    "soul_jazz_riff": {"bass": RIFF_BASS, "riff_keys": RIFF_BASS},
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
    out = []
    for i, (b0, blen, (n, d)) in enumerate(song.spec.bars):
        m = Metre(f"{n}/{d}")
        for s, e, _c in spans:
            a, b = max(s, b0), min(e, b0 + blen)
            if b <= a + 1e-9:
                continue
            nxt = at(b) if b < song.end_q - 1e-9 else None
            out.append(Ctx(at(a), nxt, m, i, hyper_weight(i), lo, hi, a, b, b0, song.spec.key_at(a), style, melody,
                           (), riff, abs(b0 - last_bar) < 1e-9))
    return out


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
        k = (n.role, n.pitch)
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
    """boogie_pattern_share: boogie notes that are the root, fifth, sixth or flat seventh of their chord."""
    at = readings_by_time(song)
    body = [n for n in notes if n.role == "boogie"]
    ok = sum(1 for n in body if (n.pitch - name_pc(at(n.onset).root)) % 12 in BOOGIE_PCS)
    return {"boogie_notes": len(body), "boogie_pattern_share": ok / max(len(body), 1),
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


THRESHOLDS = {"bass_on_beat1_share": (">=", 0.90), "beat4_approach_share": (">=", 0.80),
              "bass_out_of_range": ("==", 0), "boogie_pattern_share": ("==", 1.0),
              "boogie_out_of_range": ("==", 0), "riff_translation_exact": ("==", 1.0)}


def check_rules(song, notes: list[PNote], hits: list[DrumHit], texture: str) -> dict:
    """Numbers per rule for the texture's parts (like accomp.check_rules_electro)."""
    rules: dict = {"texture": texture, "notes": len(notes), "hits": len(hits)}
    roles = {n.role for n in notes}
    if "walk" in roles:
        rules.update(walking_rules(song, notes))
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
