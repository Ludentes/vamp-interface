"""Harmony theory on music21: declared keys, chord readings, cadences and melody rules.

This module and `meter` are the only places music21 enters the composer (composer-fundamentals design,
`docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md`, *Boundaries*). Validators, scorers and the
renderer ask `harmony`; they never import music21. music21 is imported lazily (`_m21`), and every music21 exception
raised here is re-raised as a ValueError naming our input.

The key is always the declared one (plan, lead sheet, sidecar): music21's key finder is never called here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

MODES = ("major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "aeolian", "locrian",
         "harmonic_minor", "melodic_minor")
_MINOR_THIRD_MODES = frozenset({"minor", "dorian", "phrygian", "aeolian", "locrian", "harmonic_minor",
                                "melodic_minor"})
_KEY_FORMS = ("Eb, F#, Cm, Bbm (major and minor), or a tonic and a mode: F dorian, D mixolydian, "
              "A harmonic_minor; modes: " + ", ".join(MODES))
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_NEUTRAL_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")  # music21's Pitch(midi) spelling


class _M21:
    """The music21 submodules harmony uses, imported on first need (1.25 s)."""
    _mods = None

    def __getattr__(self, name):
        if _M21._mods is None:
            from music21 import (analysis, chord, interval, key, pitch, roman, scale,  # noqa: F401
                                 voiceLeading)
            import music21.analysis.harmonicFunction  # noqa: F401
            _M21._mods = {"analysis": analysis, "chord": chord, "interval": interval, "key": key, "pitch": pitch,
                          "roman": roman, "scale": scale, "voiceLeading": voiceLeading}
        return _M21._mods[name]


_m21_mods = _M21()


def _m21() -> _M21:
    """Lazy music21: `_m21().key.Key(...)`."""
    return _m21_mods


def m21_name(name: str) -> str:
    """Our spelling (Eb, F#, Bbb) -> music21's (E-, F#, B--): the one place flats are translated."""
    return name[0] + name[1:].replace("b", "-")


def our_name(m21: str) -> str:
    """music21's spelling (E-, F#) -> ours (Eb, F#)."""
    return m21[0] + m21[1:].replace("-", "b")


def name_pc(name: str) -> int:
    pc = _LETTER_PC[name[0]]
    for ch in name[1:]:
        pc += 1 if ch == "#" else -1 if ch == "b" else 0
    return pc % 12


def _alter(name: str) -> int:
    return sum(1 if ch == "#" else -1 if ch == "b" else 0 for ch in name[1:])


def _with_octave(name: str, midi: int) -> str:
    """`Eb` + 63 -> `Eb4`; the octave follows the letter, as staged.midi reads it (Cb4 = 59, B#3 = 60)."""
    octave = (midi - _LETTER_PC[name[0]] - _alter(name)) // 12 - 1
    return f"{name}{octave}"


def _simple(name: str) -> str:
    """A double accidental replaced by its plain enharmonic (F## -> G, Bbb -> A): staged.midi reads one sign only."""
    if "##" in name or "bb" in name[1:]:
        return (_SHARP_NAMES if "##" in name else _FLAT_NAMES)[name_pc(name)]
    return name


@dataclass(frozen=True)
class KeySpec:
    """The declared key: a spelled tonic (`Eb`, `F#`) and a mode (one of MODES)."""
    tonic: str
    mode: str

    def _m21_scale(self):
        """music21's key (the seven modes) or scale (harmonic, melodic minor) for this declared key."""
        m = _m21()
        try:
            if self.mode == "harmonic_minor":
                return m.scale.HarmonicMinorScale(m21_name(self.tonic))
            if self.mode == "melodic_minor":
                return m.scale.MelodicMinorScale(m21_name(self.tonic))
            return m.key.Key(m21_name(self.tonic), self.mode)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"key {self.name!r}: music21 cannot build it ({e})") from e

    @property
    def sharps(self) -> int:
        """The key signature (sharps > 0, flats < 0); harmonic and melodic minor use the minor key's."""
        mode = "minor" if self.mode in ("harmonic_minor", "melodic_minor") else self.mode
        return _signature(self.tonic, mode)

    @property
    def names(self) -> dict[int, str]:
        """Pitch class -> spelled name for the mode's collection (minor: natural minor plus the leading tone)."""
        return _collection_names(self)

    @property
    def pcs(self) -> frozenset[int]:
        return frozenset(self.names)

    @property
    def is_minor_third(self) -> bool:
        return self.mode in _MINOR_THIRD_MODES

    @property
    def name(self) -> str:
        if self.mode == "major":
            return self.tonic
        if self.mode == "minor":
            return self.tonic + "m"
        return f"{self.tonic} {self.mode}"

    def __str__(self) -> str:
        return self.name

    def spell(self, midi: int) -> str:
        """The note's name in this key with its octave (`Eb4` in Cm, `D#4` in E). The mode's own tones keep the
        scale's spelling; others take the signature's direction (sharps in a sharp key, flats in a flat key,
        music21's default C# Eb F# G# Bb with no signature). Never a double sharp or flat."""
        pc = midi % 12
        name = self.names.get(pc)
        if name is None:
            table = _SHARP_NAMES if self.sharps > 0 else _FLAT_NAMES if self.sharps < 0 else _NEUTRAL_NAMES
            name = table[pc]
        return _with_octave(_simple(name), midi)

    def degree(self, pitch: int | str) -> tuple[int, int]:
        """(1..7, alteration in semitones) of a MIDI pitch (spelled in this key first) or a spelled name (`Ab4`),
        by music21's getScaleDegreeAndAccidentalFromPitch. Minor reads against natural minor: B in C minor is
        (7, +1)."""
        text = self.spell(pitch) if isinstance(pitch, int) else str(pitch)
        m = _m21()
        try:
            p = m.pitch.Pitch(m21_name(re.sub(r"-?\d+$", "", text)))
            deg, acc = self._m21_scale().getScaleDegreeAndAccidentalFromPitch(p)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"cannot read the degree of {pitch!r} in {self.name}: {e}") from e
        return deg, int(acc.alter) if acc is not None else 0

    def abc_key(self) -> str:
        """The native ABC `K:` with this key's signature: a minor-third mode as the minor key with that signature,
        another mode as the major key with it; harmonic and melodic minor as `<tonic>m`; major and minor as is."""
        if self.mode in ("major", "minor"):
            return self.name
        if self.mode in ("harmonic_minor", "melodic_minor"):
            return self.tonic + "m"
        mode = "minor" if self.is_minor_third else "major"
        tonic = _tonic_for_signature(self.sharps, mode)
        return tonic + ("m" if mode == "minor" else "")

    def transposed(self, semitones: int) -> "KeySpec":
        """The same mode a number of semitones away, spelled with the fewest accidentals (at most 7); on a tie
        (F#/Gb) the letter music21's transpose gives. A whole number of octaves keeps the key as written."""
        if semitones % 12 == 0:
            return self
        m = _m21()
        try:
            moved = our_name(m.pitch.Pitch(m21_name(self.tonic)).transpose(semitones).name)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"cannot transpose {self.name} by {semitones}: {e}") from e
        pc = name_pc(moved)
        cands = set(_one_sign_names(pc))
        sig_mode = "minor" if self.mode in ("harmonic_minor", "melodic_minor") else self.mode
        scored = []
        for n in cands:
            try:
                s = abs(_signature(n, sig_mode))
            except ValueError:
                continue
            if s <= 7:
                scored.append((s, n != moved, n))
        if not scored:
            raise ValueError(f"{self.name} transposed by {semitones} has no spelling with at most 7 accidentals")
        return KeySpec(min(scored)[2], self.mode)


def _one_sign_names(pc: int) -> list[str]:
    """Every name of a pitch class with at most one accidental (E#, Fb, B#, Cb included)."""
    out = []
    for letter, lpc in _LETTER_PC.items():
        for sign, d in (("", 0), ("#", 1), ("b", -1)):
            if (lpc + d) % 12 == pc:
                out.append(letter + sign)
    return out


@lru_cache(maxsize=None)
def _signature(tonic: str, mode: str) -> int:
    try:
        return int(_m21().key.Key(m21_name(tonic), mode).sharps)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"key {tonic} {mode}: music21 cannot build it ({e})") from e


@lru_cache(maxsize=None)
def _tonic_for_signature(sharps: int, mode: str) -> str:
    try:
        return our_name(_m21().key.KeySignature(sharps).asKey(mode).tonic.name)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"no {mode} key has {sharps} sharps: {e}") from e


@lru_cache(maxsize=None)
def _collection_names(k: KeySpec) -> dict[int, str]:
    sc = k._m21_scale()
    pitches = sc.pitches if hasattr(sc, "pitches") else sc.getPitches()
    out = {}
    for p in pitches:
        out.setdefault(p.pitchClass, our_name(p.name))
    if k.mode == "minor":  # the raised leading tone sings in minor (old spec.MINOR); G3 can only rise
        lt = (name_pc(k.tonic) + 11) % 12
        if lt not in out:
            letter = "ABCDEFG"[("ABCDEFG".index(k.tonic[0]) + 6) % 7]
            nat = _LETTER_PC[letter]
            sign = (lt - nat) % 12
            out[lt] = letter + {0: "", 1: "#", 2: "##", 11: "b"}[sign]
    return out


_KEY_RE = re.compile(r"\s*([A-G](?:#|b)?)\s*(m)?\s*")
_MODE_RE = re.compile(r"\s*([A-G](?:#|b)?)\s+([A-Za-z_]+)\s*")


def parse_key(text: str) -> KeySpec:
    """`Eb`, `F#`, `Cm`, `Bbm`, `F dorian`, `D Mixolydian`, `A harmonic_minor` -> KeySpec; anything else is a
    ValueError naming the accepted forms."""
    s = str(text)
    m = _KEY_RE.fullmatch(s)
    if m:
        k = KeySpec(m.group(1), "minor" if m.group(2) else "major")
    else:
        m = _MODE_RE.fullmatch(s)
        mode = m.group(2).lower() if m else None
        if not m or mode not in MODES:
            raise ValueError(f"key {text!r}: write a key like {_KEY_FORMS}")
        k = KeySpec(m.group(1), mode)
    if abs(k.sharps) > 7:
        raise ValueError(f"key {text!r} needs {abs(k.sharps)} accidentals in its signature; write its "
                         f"enharmonic, which needs at most 7")
    return k


def m21_chord(c) -> "music21.chord.Chord":
    """Our parsed chord (spec.Chord) as a spelled music21 chord: the root as written, every interval of
    `c.spelling` transposed up from it, the slash bass as written below. The root is pinned (music21 would read
    C6 as Am7). music21 never parses the symbol string: this is the only bridge from our grammar to its chords."""
    m = _m21()
    if not c.root_name:
        raise ValueError(f"chord {c.symbol!r} has no spelled root (build it with spec.parse_chord)")
    try:
        root = m.pitch.Pitch(m21_name(c.root_name) + "4")
        pitches = [m.interval.Interval(n).transposePitch(root) for n in c.spelling]
        ch = m.chord.Chord(pitches)
        ch.root(pitches[0])
        if c.bass_name and c.bass_name != c.root_name:
            bass = m.pitch.Pitch(m21_name(c.bass_name) + "3")
            ch.add(bass)
            ch.bass(bass)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot spell chord {c.symbol!r}: {e}") from e
    return ch


# ---- chord readings -------------------------------------------------------------------------------------------

KINDS = ("diatonic", "applied", "mixture", "neapolitan", "aug6", "tritone_sub", "backdoor", "mediant",
         "common_tone", "passing_dim", "picardy", "modal", "chromatic")
FUNCTIONS = ("T", "S", "D", "colour", "passing", "embellishing")
_LOWER = frozenset({"m", "m7", "m6", "mmaj7", "dim", "dim7", "hdim7"})   # chord_quality classes with a minor third
_SEVENTH = frozenset({"dom", "m7", "hdim7", "dim7", "mmaj7"})


@dataclass(frozen=True)
class ChordReading:
    """One chord symbol understood in its local key and its context (design, *Interface of harmony*).

    `degree` and `alteration` place the root in the declared key; `alteration` is 0 for a root on the key's
    collection (the raised leading tone of a minor key included), so it is the accidental the figure shows."""
    symbol: str
    root: str
    bass: str
    pcs: frozenset
    quality: str
    degree: int
    alteration: int
    inversion: int
    seventh: bool
    kind: str
    function: str
    target: str | None
    confirmed: bool | None
    figure: str


def _parse(sym: str):
    from .spec import parse_chord
    try:
        return parse_chord(0.0, sym)
    except Exception as e:  # noqa: BLE001  the grammar's own messages name the quality, ours the symbol
        raise ValueError(f"cannot read chord symbol {sym!r}: {e}") from e


@lru_cache(maxsize=None)
def _semitones(name: str) -> int:
    return int(_m21().interval.Interval(name).semitones)


def _core_pcs(c) -> frozenset:
    """The chord's root, third (or suspension), fifth and seventh: what decides whether it lies on a collection.
    Added sixths and tensions (9, 11, 13 and their alterations) are colour on top (Gm6 is still i in G minor)."""
    return frozenset((c.root + _semitones(n)) % 12 for n in c.spelling if int(n[1:]) in (1, 2, 3, 4, 5, 7))


def _inversion(c) -> int:
    """From the slash bass: 1 when it is the third, 2 the fifth, 3 the seventh; 0 in root position or when the bass
    is not a chord tone (C/D, a pedal: read in root position, the bass as written)."""
    if c.bass == c.root:
        return 0
    by_pc = {(c.root + _semitones(n)) % 12: int(n[1:]) for n in c.spelling}
    return {3: 1, 4: 1, 2: 1, 5: 2, 7: 3}.get(by_pc.get(c.bass), 0)


def _numeral(degree: int, alteration: int, upper: bool) -> str:
    n = ("I", "II", "III", "IV", "V", "VI", "VII")[degree - 1]
    sign = ("#" * alteration) if alteration > 0 else ("b" * -alteration)
    return sign + (n if upper else n.lower())


def _figure(degree: int, alteration: int, quality: str, c, inversion: int, seventh: bool) -> str:
    """Our display figure from the structured fields (never music21's figure string): front alteration, numeral
    (case from the third), quality sign, seventh and inversion figures (6, 64; 7, 65, 43, 42)."""
    head = _numeral(degree, alteration, quality not in _LOWER)
    sign = {"dim": "°", "dim7": "°", "hdim7": "ø", "aug": "+"}.get(quality, "")
    if quality == "sus":
        sign = "sus4" if 5 in c.intervals else "sus2"
    if seventh:
        if quality == "maj" and 11 in c.intervals:   # a major seventh: never the dominant seventh's figure
            sign = "maj"
        if inversion:
            return head + sign + ("65", "43", "42")[inversion - 1]
        tail = {"mmaj7": "(maj7)", "maj": "7"}.get(quality, "7")
        if quality == "dom" and 4 not in c.intervals:
            tail = "7sus4"
        return head + sign + tail
    return head + sign + ("", "6", "64", "")[inversion]


def _m21_figure(degree: int, alteration: int, quality: str, seventh: bool) -> str:
    """The figure music21's RomanNumeral reads (o for diminished, ø half-diminished, + augmented)."""
    sign = {"dim": "o", "dim7": "o", "hdim7": "ø", "aug": "+"}.get(quality, "")
    return _numeral(degree, alteration, quality not in _LOWER) + sign + ("7" if seventh else "")


@lru_cache(maxsize=None)
def _diatonic_function(figure: str, degree: int, quality: str, key: KeySpec) -> str:
    """T, S, D or colour of a chord on a major or minor key's collection. music21 first
    (analysis.harmonicFunction.romanToFunction), mapped by the upper case of its first letter; exactly three named
    exceptions keep today's verdicts (pre-flight F1, plan Task 5)."""
    # 1. The leading-tone chord (vii°, vii°7, viiø7) is dominant: music21 gives it no function.
    if degree == 7 and quality in ("dim", "dim7", "hdim7"):
        return "D"
    # 2. VI in a minor key is a tonic substitute: music21 says sP; the DC and Picardy patterns rely on T.
    if key.mode == "minor" and degree == 6:
        return "T"
    # 3. iii in major, III and VII in minor are colour: music21 says Dp, tP, dP; today's roles give them none, and
    #    reading iii as D would turn Em -> C into a PAC.
    if (key.mode == "major" and degree == 3) or (key.mode == "minor" and degree in (3, 7)):
        return "colour"
    m = _m21()
    try:
        mkey = m.key.Key(m21_name(key.tonic), key.mode)
        fn = m.analysis.harmonicFunction.romanToFunction(m.roman.RomanNumeral(figure, mkey))
    except Exception as e:  # noqa: BLE001  every music21 exception re-raised naming our input (brief, Task 3)
        raise ValueError(f"cannot read the function of {figure} in {key.name}: {e}") from e
    letter = str(fn.value if hasattr(fn, "value") else fn)[:1].upper() if fn else ""
    return letter if letter in ("T", "S", "D") else "colour"


@dataclass
class _Ctx:
    """What the rules see while reading chord i: the parsed chords, the plain readings, the key and style."""
    chords: list
    plain: list            # ChordReading with kind/function from the collection only (before context rules)
    key: KeySpec
    style: object
    final_is_song_end: bool
    readings: list = None  # the readings made so far (left to right), for rules that look at the previous chord


def _plain(c, sym: str, key: KeySpec) -> ChordReading:
    """The reading from the chord and the key alone: degree, figure, and diatonic / modal / chromatic."""
    degree, alt = key.degree(c.root_name)
    if c.root in key.pcs:
        alt = 0
    quality = _chord_quality(c)
    inversion = _inversion(c)
    seventh = quality in _SEVENTH or (quality == "maj" and 11 in c.intervals)
    figure = _figure(degree, alt, quality, c, inversion, seventh)
    if key.mode in ("major", "minor") and _core_pcs(c) <= key.pcs:
        kind = "diatonic"
        function = _diatonic_function(_m21_figure(degree, alt, quality, seventh), degree, quality, key)
    elif key.mode not in ("major", "minor") and c.root in key.pcs \
            and not (quality == "dom" and (c.root + 4) % 12 not in key.pcs):
        # a modal key: every chord rooted on the mode's collection is modal with its degree in the mode (music21
        # reads Dm7 in F dorian as vi7, the Dorian sixth's chord); colour except the tonic. A dominant seventh whose
        # major third lies outside the mode (C7 in F dorian: E) is not the mode's chord: chromatic, so a style
        # names it unless its menu lists the figure (review fix round 1)
        kind, function = "modal", "T" if degree == 1 else "colour"
    else:
        kind, function = "chromatic", "colour"
    return ChordReading(sym, c.root_name, c.bass_name, c.pcs, quality, degree, alt, inversion, seventh, kind,
                        function, None, None, figure)


def _chord_quality(c) -> str:
    from .styles import chord_quality
    return chord_quality(c)


def _menu_entry(style, figure: str):
    for e in getattr(style, "chord_menu", ()):
        if e.figure == figure and "/" not in e.figure:   # an applied figure is permission only
            return e
    return None


def _read(i: int, ctx: _Ctx) -> ChordReading:
    r = _read_rules(i, ctx)
    if getattr(ctx.style, "dominant_needs_seventh", False) and r.function == "D" and r.quality != "dom":
        return replace(r, function="colour")   # the style's dominant is a seventh chord: V, vii° are no dominants
    ii = getattr(ctx.style, "ii_predominant_qualities", ())
    if ii and r.function == "S" and r.degree == 2 and r.alteration == 0 and r.quality not in ii:
        return replace(r, function="colour")   # the style's ii is a predominant only in these qualities (m7, ø7, m)
    return r


def _read_rules(i: int, ctx: _Ctx) -> ChordReading:
    p = ctx.plain[i]
    e = _menu_entry(ctx.style, p.figure)
    if e is not None:   # the style's menu first: the entry decides kind and function
        return replace(p, kind=e.kind, function=e.function)
    for rule in _RULES:
        r = rule(i, ctx)
        if r is not None:
            return r
    return p


def _pc_name(pc: int, key: KeySpec) -> str:
    """A pitch class's name in the key, without octave (`G`, `Eb`)."""
    return re.sub(r"-?\d+$", "", key.spell(60 + pc % 12))


def _target_numeral(pc: int, key: KeySpec, name: str | None = None) -> str:
    """The figure of the key's own chord on this root (`V`, `vi`, `ii`, `vii°`): what an applied chord leans to.
    A root off the collection keeps its accidental and reads major; `name` spells it (the chord's own letter),
    else the key's signature does."""
    deg, alt = key.degree(name or _pc_name(pc, key))
    pcs = key.pcs
    if pc % 12 not in pcs:
        return _numeral(deg, alt, True)
    if (pc + 4) % 12 in pcs:
        return _numeral(deg, 0, True)
    dim = (pc + 6) % 12 in pcs and (pc + 7) % 12 not in pcs
    return _numeral(deg, 0, False) + ("°" if dim else "")


def _chord_key(c) -> KeySpec:
    """The key a chord would be the tonic of: tonic = its root as written, mode from its third (d4)."""
    return KeySpec(c.root_name, "minor" if 3 in c.intervals and 4 not in c.intervals else "major")


def _applied_figure(c, quality: str, inversion: int, seventh: bool, tk: KeySpec) -> tuple[int, str] | None:
    """(degree, figure) of the chord read in the target key when that reading is V, V7, vii°, vii°7 or viiø7."""
    try:
        deg, alt = tk.degree(c.root_name)
    except ValueError:
        return None
    if c.root in tk.pcs:
        alt = 0
    if alt != 0:
        return None
    if deg == 5 and (quality == "dom" or (quality == "maj" and 11 not in c.intervals)):
        return deg, _figure(deg, 0, quality, c, inversion, seventh)
    if deg == 7 and quality in ("dim", "dim7", "hdim7"):
        return deg, _figure(deg, 0, quality, c, inversion, seventh)
    return None


def _is_candidate(c, p: ChordReading, key: KeySpec) -> bool:
    """Applied candidates: dominant quality, a diminished or half-diminished seventh (or diminished triad), or a
    major triad not diatonic to the local key (design, *Applied target confirmed by the next chord*)."""
    if p.quality in ("dom", "dim7", "hdim7"):
        return True
    if p.quality == "dim":
        return p.kind not in ("diatonic", "modal")
    return p.quality == "maj" and not p.seventh and 11 not in c.intervals and p.kind not in ("diatonic", "modal")


def _same_chord(a, b) -> bool:
    return a.root == b.root and _chord_quality(a) == _chord_quality(b)


def _resolution(i: int, ctx: _Ctx) -> int | None:
    """Index of the chord that confirms chord i: the next chord, looking past restatements of chord i itself
    (`D7 D7 G`) and past a cadential six-four over the would-be target's root (`D7 C/G G7`: the 6-4 delays the
    target, as I6/4 delays V). None at the end."""
    chords = ctx.chords
    j = i + 1
    while j < len(chords) and _same_chord(chords[j], chords[i]):
        j += 1
    if j >= len(chords):
        return None
    targets = {(chords[i].root + 5) % 12, (chords[i].root + 1) % 12}   # a fifth below (dominant), a semitone up (dim)
    k = j + 1
    if _inversion(chords[j]) == 2 and chords[j].bass in targets and k < len(chords) and chords[k].root == chords[j].bass:
        return k
    return j


def _target_name(c) -> str:
    """The would-be target's root spelled from the chord's own root (a perfect fifth below), never by the local
    key's signature: the reading must not depend on the key's spelling (review of slice 1, Important 2)."""
    m = _m21()
    try:
        return our_name(m.pitch.Pitch(m21_name(c.root_name)).transpose("P-5").name)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot spell a fifth below {c.root_name}: {e}") from e


def _rule_applied(i: int, ctx: _Ctx) -> ChordReading | None:
    """An applied chord, confirmed by the next chord: read in the next chord's key it is V, V7, vii°, vii°7 or
    viiø7, and the next chord is not the local tonic (chains confirm the same way). A deceptive move confirms too:
    the next root a semitone or whole tone above the chord's own root, the style allowing deceptive moves, the
    would-be target (a fifth below) not the local tonic (F8). preferSecondaryDominants is never used."""
    j = _resolution(i, ctx)
    if j is None:
        return None
    c, p, n, key = ctx.chords[i], ctx.plain[i], ctx.chords[j], ctx.key
    if not _is_candidate(c, p, key) or n.root == name_pc(key.tonic):
        return None
    hit = _applied_figure(c, p.quality, p.inversion, p.seventh, _chord_key(n))
    if hit is not None:
        x = _target_numeral(n.root, key, n.root_name)
        return replace(p, kind="applied", function="D", target=x, confirmed=True, figure=f"{hit[1]}/{x}")
    expected = (c.root + 5) % 12          # a fifth below: the target of a dominant
    # a major triad that the parallel minor holds (bVI, bVII, bIII in a major key) is mixture, not a deceptive V/x
    borrowed = key.mode == "major" and p.quality == "maj" and _core_pcs(c) <= KeySpec(key.tonic, "minor").pcs
    if (p.quality == "dom" or (p.quality == "maj" and not p.seventh and not borrowed)) \
            and (n.root - c.root) % 12 in (1, 2) and j == i + 1 \
            and ctx.style.deceptive and expected != name_pc(key.tonic):
        tname = _target_name(c)
        x = _target_numeral(expected, key, tname)
        hit = _applied_figure(c, p.quality, p.inversion, p.seventh, KeySpec(tname, "major"))
        if hit is not None:
            return replace(p, kind="applied", function="D", target=x, confirmed=True, figure=f"{hit[1]}/{x}")
    return None


def _rule_tritone_backdoor(i: int, ctx: _Ctx) -> ChordReading | None:
    """A dominant chord a semitone above the next chord's root is a tritone substitute (subV7/x, subV7 before the
    tonic); a dominant on bVII going to the tonic is the backdoor dominant. Both dominant function."""
    if i + 1 >= len(ctx.chords):
        return None
    c, p, n, key = ctx.chords[i], ctx.plain[i], ctx.chords[i + 1], ctx.key
    if p.quality != "dom":
        return None
    tonic = name_pc(key.tonic)
    if c.root == (n.root + 1) % 12:
        x = _target_numeral(n.root, key)
        fig = "subV7" if n.root == tonic else f"subV7/{x}"
        return replace(p, kind="tritone_sub", function="D", target=x, confirmed=True, figure=fig)
    if c.root == (tonic - 2) % 12 and n.root == tonic:
        return replace(p, kind="backdoor", function="D", target=_target_numeral(tonic, key), confirmed=True)
    return None


def unconfirmed_message(r: ChordReading, key: KeySpec) -> str:
    """What an applied candidate that did not reach its target should do: `"D7 is V7/V: it should go to G (or to
    another applied chord)"`. The would-be target is recomputed from the root (F9): a fifth below for a dominant or
    major chord, a semitone above for a diminished one."""
    root = name_pc(r.root)
    if r.quality in ("dim7", "hdim7", "dim"):
        target = (root + 1) % 12
        head = {"dim7": "vii°7", "hdim7": "viiø7", "dim": "vii°"}[r.quality]
    else:
        target = (root + 5) % 12
        head = "V7" if r.seventh or r.quality == "dom" else "V"
    return (f"{r.symbol} is {head}/{_target_numeral(target, key)}: it should go to {_pc_name(target, key)} "
            f"(or to another applied chord)")


def _rule_passing_dim(i: int, ctx: _Ctx) -> ChordReading | None:
    """A dim7 between two chords whose roots it fills by semitones (C C#°7 Dm): passing. Runs before the applied
    rule, which would otherwise read every passing dim7 as the leading-tone chord of its goal (F2)."""
    if ctx.plain[i].quality != "dim7" or i == 0 or i + 1 >= len(ctx.chords):
        return None
    prev, c, n = ctx.chords[i - 1], ctx.chords[i], ctx.chords[i + 1]
    if c.root == (prev.root + 1) % 12 and n.root == (c.root + 1) % 12:
        return replace(ctx.plain[i], kind="passing_dim", function="passing")
    return None


def _aug6_figure(c) -> str | None:
    """It6, Fr6 or Ger6 when the chord, its minor seventh respelled as an augmented sixth (Ab7: Gb -> F#; Ab7b5
    also Ebb -> D), is one by
    music21's tests (music21 does not call our Ab C Eb Gb an augmented sixth: pre-flight probe q2)."""
    if "m7" not in c.spelling:
        return None
    # the seventh is the augmented sixth; a flat fifth (Ab7b5: Ebb) is the French sixth's augmented fourth (D)
    respelled = replace(c, spelling=tuple({"m7": "A6", "d5": "A4"}.get(n, n) for n in c.spelling),
                        bass_name=c.root_name, bass=c.root)
    m = _m21()
    ch = m.chord.Chord(m21_chord(respelled).pitches)   # unpinned root: music21's tests read the root themselves
    for test, fig in (("isItalianAugmentedSixth", "It6"), ("isFrenchAugmentedSixth", "Fr6"),
                      ("isGermanAugmentedSixth", "Ger6")):
        if getattr(ch, test)():
            return fig
    return None


def _rule_aug6(i: int, ctx: _Ctx) -> ChordReading | None:
    """An augmented sixth needs its context (F3): a previous chord of function T or S and a next chord that is V
    (a dominant-quality or major chord on degree 5) or a cadential I6/4, its bass a semitone below the chord's root.
    Without it the same chord is Task 6's tritone substitute."""
    if i == 0 or i + 1 >= len(ctx.chords) or ctx.readings[i - 1].function not in ("T", "S"):
        return None
    p, n = ctx.plain[i], ctx.plain[i + 1]
    # a chromatic chord whose root (the augmented sixth's bass, b6) falls a semitone to the next bass: a diatonic
    # V7 between iv and V (G B D F, enharmonically a German sixth on G) stays V7
    if p.kind in ("diatonic", "modal") or ctx.chords[i + 1].bass != (ctx.chords[i].root - 1) % 12:
        return None
    is_v = n.degree == 5 and n.alteration == 0 and n.quality in ("dom", "maj")
    is_cad64 = n.degree == 1 and n.alteration == 0 and n.inversion == 2
    if not (is_v or is_cad64):
        return None
    fig = _aug6_figure(ctx.chords[i])
    if fig is None:
        return None
    return replace(ctx.plain[i], kind="aug6", function="S", figure=fig)


def _rule_collection(i: int, ctx: _Ctx) -> ChordReading | None:
    """music21's plain reading for a chord on the key's collection: diatonic (major, minor) or modal."""
    p = ctx.plain[i]
    return p if p.kind in ("diatonic", "modal") else None


def _rule_neapolitan(i: int, ctx: _Ctx) -> ChordReading | None:
    """bII, a major triad, in first inversion (the third in the bass): the Neapolitan sixth, subdominant."""
    p = ctx.plain[i]
    if p.degree == 2 and p.alteration == -1 and p.quality == "maj" and not p.seventh and p.inversion == 1:
        return replace(p, kind="neapolitan", function="S")
    return None


def _rule_common_tone(i: int, ctx: _Ctx) -> ChordReading | None:
    """A dim7 that holds the next chord's root (C°7 -> C): the common-tone diminished, embellishing."""
    if ctx.plain[i].quality != "dim7" or i + 1 >= len(ctx.chords):
        return None
    if ctx.chords[i + 1].root in ctx.chords[i].pcs:
        return replace(ctx.plain[i], kind="common_tone", function="embellishing", figure="ct°7")
    return None


def _rule_mixture(i: int, ctx: _Ctx) -> ChordReading | None:
    """A chord of a major key borrowed from its parallel minor (iv, bVI, bIII, bVII, i, v, ii°): mixture, with the
    function of the chord it replaces (its function in the parallel minor)."""
    key = ctx.key
    if key.mode != "major":
        return None
    c, p = ctx.chords[i], ctx.plain[i]
    par = KeySpec(key.tonic, "minor")
    if not _core_pcs(c) <= par.pcs:
        return None
    return replace(p, kind="mixture", function=_plain(c, p.symbol, par).function)


def _triad_quality(pcs_from_root: frozenset) -> str:
    if 4 in pcs_from_root:
        return "aug" if 8 in pcs_from_root and 7 not in pcs_from_root else "maj"
    if 3 in pcs_from_root:
        return "dim" if 6 in pcs_from_root and 7 not in pcs_from_root else "min"
    return "other"


def _rule_mediant(i: int, ctx: _Ctx) -> ChordReading | None:
    """A chromatic mediant: the root a third from the previous chord's root (either direction) and a quality change
    (its triad differs from the key's own chord on that root, or the root is off the collection). Colour."""
    if i == 0:
        return None
    c, key = ctx.chords[i], ctx.key
    if ctx.plain[i].quality in ("dom", "dim7", "hdim7"):
        return None   # a mediant is a triad with a quality change; a dominant or diminished seventh is an applied
                      # candidate, and an unconfirmed one must stay visible to Progression.unconfirmed()
    if (c.root - ctx.chords[i - 1].root) % 12 not in (3, 4, 8, 9):
        return None
    if c.root in key.pcs:
        on = {(q - c.root) % 12 for q in key.pcs}
        third = next((x for x in (4, 3) if x in on), 0)     # major third first: the raised leading tone of minor
        fifth = next((x for x in (7, 6, 8) if x in on), 0)
        if _triad_quality(c.intervals) == _triad_quality(frozenset({third, fifth})):
            return None
    return replace(ctx.plain[i], kind="mediant", function="colour")


def _rule_picardy(i: int, ctx: _Ctx) -> ChordReading | None:
    """The song's final tonic with a major third in a minor key: the Picardy third, tonic."""
    c, key = ctx.chords[i], ctx.key
    last = i == len(ctx.chords) - 1 and ctx.final_is_song_end
    if key.mode == "minor" and last and c.root == name_pc(key.tonic) and 4 in c.intervals:
        return replace(ctx.plain[i], kind="picardy", function="T")
    return None


# General rules in reading order (F2): passing_dim -> applied -> aug6 -> tritone_sub/backdoor -> (on the collection:
# diatonic, modal) -> neapolitan -> common_tone -> mixture -> mediant -> picardy -> chromatic (the plain reading).
_RULES: list = [_rule_passing_dim, _rule_applied, _rule_aug6, _rule_tritone_backdoor, _rule_collection,
                _rule_neapolitan, _rule_common_tone, _rule_mixture, _rule_mediant, _rule_picardy]


class Progression:
    """The readings of one line or song in its declared key (one `analyse` call; music21 objects built once)."""

    def __init__(self, readings: list[ChordReading], key: KeySpec, style, next_symbol: str | None):
        self.readings = readings
        self.key = key
        self.style = style
        self.next_symbol = next_symbol

    _next_plain: ChordReading | None = None   # the plain reading of next_symbol (the chord after the last)

    def __repr__(self) -> str:
        return f"Progression({[r.figure for r in self.readings]}, {self.key.name})"

    def _at(self, i: int) -> ChordReading | None:
        if 0 <= i < len(self.readings):
            return self.readings[i]
        return self._next_plain if i == len(self.readings) else None

    def arrival_index(self, end: int) -> int:
        """The index where the chord at `end` arrived: repeated readings of the same chord (same root and quality)
        before it are merged, so in `G7 C | C` the C at index 2 arrived at index 1."""
        def same(a, b):
            return name_pc(a.root) == name_pc(b.root) and a.quality == b.quality
        j = end
        while j > 0 and same(self.readings[j - 1], self.readings[end]):
            j -= 1
        return j

    def arrival(self, end: int) -> tuple[ChordReading | None, ChordReading]:
        """(approach, arrival) at index `end`, on harmonic change (arrival_index), so `G7 C | C` arrives on C from
        G7."""
        j = self.arrival_index(end)
        return (self.readings[j - 1] if j > 0 else None), self.readings[j]

    def cadence_at(self, end: int, style) -> str | None:
        """The first of the style's cadences (dict order) whose pattern matches at index `end`. For reporting and
        the score only: PAC and IAC share their approach and arrival (they differ in skeleton degrees, checked on
        the melody), so this never returns IAC; validators test the declared cadence with Cadence.matches."""
        approach, arrival = self.arrival(end)
        pre = self.pre_approach(end)
        for name, cad in style.cadences.items():
            if cad.matches(approach, arrival, self.key, pre):
                return name
        return None

    def pre_approach(self, end: int) -> ChordReading | None:
        """The reading before the approach of the arrival at `end`, on harmonic change (the ii of a ii–V–I);
        None when the approach opens the progression."""
        j = self.arrival_index(end)
        if j == 0:
            return None
        k = self.arrival_index(j - 1)
        return self.readings[k - 1] if k > 0 else None

    def unconfirmed(self) -> list[int]:
        """Indices of applied candidates (a dominant seventh, a diminished or half-diminished seventh, a non-diatonic
        diminished or major triad) that no rule read: they did not reach the chord they lean to
        (`unconfirmed_message` says which). The menu's and the rules' readings are never listed."""
        return [i for i, r in enumerate(self.readings)
                if r.kind == "chromatic" and _is_candidate(_parse(r.symbol), r, self.key)
                and not self._modal_dominant(r)]

    def _modal_dominant(self, r: ChordReading) -> bool:
        """In a modal key, a dominant seventh a fifth above the tonic (C7 in F dorian) is the major-key dominant, not
        an applied chord: it is named by its kind (chromatic), never told to go to the tonic it already leans to."""
        return self.key.mode not in ("major", "minor") and r.quality == "dom" \
            and (name_pc(r.root) + 5) % 12 == name_pc(self.key.tonic)

    def tendencies(self, i: int) -> list["Tendency"]:
        """The pitch classes that must resolve after chord i, with direction and reason: the leading tone rises into
        a tonic arrival (style switch), an applied chord's third rises to its target's root, the seventh of every
        dominant-quality chord of dominant function falls (9, 13, 7alt too: handbook gap L6), an augmented sixth
        resolves outward, b6 falls to 5 under mixture, b2 falls to the leading tone after a Neapolitan."""
        return _tendencies(self, i)

    def six_four_violations(self) -> list[int]:
        """Indices of second-inversion triads that are not cadential (I6/4 before V), passing (the bass moves by
        step through it in one direction) or over a pedal (the same bass before and after)."""
        out = []
        for i, r in enumerate(self.readings):
            if r.inversion != 2 or r.seventh:
                continue
            prev, nxt = self._at(i - 1), self._at(i + 1)
            if nxt is not None and r.degree == 1 and r.alteration == 0 and nxt.degree == 5 \
                    and nxt.alteration == 0 and nxt.quality in ("dom", "maj"):
                continue                                                        # cadential
            if prev is not None and nxt is not None:
                a, b, c = name_pc(prev.bass), name_pc(r.bass), name_pc(nxt.bass)
                up, down = (b - a) % 12, (a - b) % 12
                if a == b == c:
                    continue                                                    # pedal
                if (up in (1, 2) and (c - b) % 12 in (1, 2)) or (down in (1, 2) and (b - c) % 12 in (1, 2)):
                    continue                                                    # passing
            out.append(i)
        return out


class _ByName:
    """A style in a cache key: styles are compared by name (a test's dataclasses.replace gets its own name)."""
    __slots__ = ("style",)

    def __init__(self, style):
        self.style = style

    def __hash__(self):
        return hash(self.style.name)

    def __eq__(self, other):
        return isinstance(other, _ByName) and self.style.name == other.style.name


def analyse(symbols: list[str], key: KeySpec, style, next_symbol: str | None = None) -> Progression:
    """Read a progression in its declared key: the style's menu first, then the general rules (design, *Order of
    reading*). `next_symbol` is the chord after the last one (the next line's first chord), None at the song's end.
    Raises ValueError naming an unreadable symbol. Cached on (symbols, key, next_symbol, style name)."""
    return _analyse(tuple(symbols), key, next_symbol, _ByName(style))


@lru_cache(maxsize=4096)
def _analyse(symbols: tuple, key: KeySpec, next_symbol: str | None, style_key: _ByName) -> Progression:
    style = style_key.style
    seq = list(symbols) + ([next_symbol] if next_symbol else [])
    chords = [_parse(s) for s in seq]
    plain = [_plain(c, s, key) for c, s in zip(chords, seq)]
    ctx = _Ctx(chords, plain, key, style, next_symbol is None, [])
    for i in range(len(symbols)):
        ctx.readings.append(_read(i, ctx))
    prog = Progression(ctx.readings, key, style, next_symbol)
    prog._next_plain = plain[len(symbols)] if next_symbol else None
    return prog


# ---- melody rules over readings (Task 9) ------------------------------------------------------------------------

def blue_pcs(key: KeySpec, style) -> frozenset[int]:
    """The style's blue notes in this key: `style.blue_notes["minor" if the key has a minor third else "major"]`
    as intervals above the tonic (the same data and lookup as the old Style.blue_pcs)."""
    t = name_pc(key.tonic)
    ivs = getattr(style, "blue_notes", {}).get("minor" if key.is_minor_third else "major", ())
    return frozenset((t + i) % 12 for i in ivs)


def _reading_chord(r: ChordReading):
    return _parse(r.symbol)


def _extensions(r: ChordReading, key: KeySpec, style) -> frozenset[int]:
    """Tones sung as chord tones besides the chord's own: the style's table for the reading's quality (and the
    older `stable_extensions` on every quality), or the chord scale's available tensions when chord scales are on."""
    root = name_pc(r.root)
    ivs = tuple(getattr(style, "stable_extensions", ())) + tuple(getattr(style, "extensions", {}).get(r.quality, ()))
    out = {(root + i) % 12 for i in ivs}
    if style.chord_scales:
        avail, avoid = chord_scale(r, key, style)
        out |= avail - avoid - r.pcs
    return frozenset(out)


def note_role(pitch: int, reading: ChordReading, key: KeySpec, style) -> str:
    """chord_tone | extension | blue | scale | outside, for a sung pitch over a chord reading. A blue note counts as
    colour only over a reading of function T or D (elsewhere it is a passing note, judged like any other)."""
    pc = pitch % 12
    if pc in reading.pcs:
        return "chord_tone"
    if pc in _extensions(reading, key, style):
        return "extension"
    if pc in blue_pcs(key, style) and reading.function in ("T", "D"):
        return "blue"
    if pc in key.pcs:
        return "scale"
    return "outside"


_LYDIAN_DOMINANT = (0, 2, 4, 6, 7, 9, 10)
_IONIAN = (0, 2, 4, 5, 7, 9, 11)
_LYDIAN = (0, 2, 4, 6, 7, 9, 11)


def chord_scale(reading: ChordReading, key: KeySpec, style) -> tuple[frozenset[int], frozenset[int]]:
    """(available tones, avoid notes) of a reading's chord scale. The chord's own tones plus the key's collection on
    the letters the chord leaves free: ii7 Dorian, V7 Mixolydian, V7/ii Mixolydian b13, V7/iii and V7/vi Phrygian
    dominant, Imaj7 Ionian (Lydian when the style's menu entry for it says Lydian); subV7 is Lydian dominant. Avoid
    notes: scale tones a minor ninth above a chord tone."""
    root = name_pc(reading.root)
    if reading.kind == "tritone_sub":
        scale = frozenset((root + i) % 12 for i in _LYDIAN_DOMINANT)
    else:
        entry = _menu_entry(style, reading.figure)
        if entry is not None and "lydian" in entry.explain.lower() and reading.quality == "maj":
            scale = frozenset((root + i) % 12 for i in _LYDIAN)
        else:
            ch = m21_chord(_reading_chord(reading))
            used = {p.step for p in ch.pitches}
            scale = frozenset(reading.pcs) | {name_pc(n) for pc, n in key.names.items() if n[0] not in used}
    avoid = frozenset(t for t in scale if t not in reading.pcs and (t - 1) % 12 in reading.pcs)
    return scale, avoid


@dataclass(frozen=True)
class Tendency:
    """A pitch class in the melody that must resolve: direction +1 rises, -1 falls; reason is the sentence the
    validators quote (`"the third of V7/V rises to G"`)."""
    pc: int
    direction: int
    reason: str


def _tendencies(prog: "Progression", i: int) -> list[Tendency]:
    r, nxt, key, st = prog.readings[i], prog._at(i + 1), prog.key, prog.style
    tonic, root = name_pc(key.tonic), name_pc(r.root)
    out = []
    vl = st.voice_leading
    if vl.leading_tone_rises and r.function != "T" and nxt is not None \
            and nxt.function == "T" and nxt.degree == 1:
        out.append(Tendency((tonic + 11) % 12, +1, "the leading tone rises to the tonic"))
    if r.kind == "applied":
        if r.quality in ("dim", "dim7", "hdim7"):
            goal = (root + 1) % 12
            out.append(Tendency(root, +1, f"the root of {r.figure} rises to {_pc_name(goal, key)}"))
        else:
            goal = (root + 5) % 12
            out.append(Tendency((root + 4) % 12, +1, f"the third of {r.figure} rises to {_pc_name(goal, key)}"))
    if r.kind == "aug6":
        out.append(Tendency(root, -1, "the augmented sixth resolves outward"))
        out.append(Tendency((root + 10) % 12, +1, "the augmented sixth resolves outward"))
    elif vl.sevenths_fall and r.quality == "dom" and r.function != "T":
        out.append(Tendency((root + 10) % 12, -1, f"the seventh of {r.symbol} falls"))
    if r.kind == "mixture" and (tonic + 8) % 12 in r.pcs:
        out.append(Tendency((tonic + 8) % 12, -1, "b6 falls to 5"))
    if r.kind == "neapolitan":
        out.append(Tendency((tonic + 1) % 12, -1, "b2 falls to the leading tone"))
    return out



NONCHORD_TYPES = ("suspension", "anticipation", "passing", "neighbour", "appoggiatura", "escape", "unprepared")


def nonchord_type(prev: int | None, pitch: int, nxt: int | None, held_from_previous_chord: bool) -> str:
    """The type of a non-chord tone from its neighbours (a step is 1 or 2 semitones; None: no note there):

    | held over, left by step     | suspension   |
    | the next note repeats it    | anticipation (the caller passes the next chord's tone as nxt) |
    | step in, step on            | passing      |
    | step in, step back          | neighbour    |
    | leap (or nothing) in, step out | appoggiatura |
    | step in, leap (or nothing) out | escape       |
    | neither side by step        | unprepared   |
    """
    def step(a, b):
        return a is not None and b is not None and 1 <= abs(a - b) <= 2
    if held_from_previous_chord and step(pitch, nxt):
        return "suspension"
    if nxt is not None and nxt == pitch:
        return "anticipation"
    s_in, s_out = step(prev, pitch), step(pitch, nxt)
    if s_in and s_out:
        return "passing" if (pitch - prev) * (nxt - pitch) > 0 else "neighbour"
    if s_out:
        return "appoggiatura"
    if s_in:
        return "escape"
    return "unprepared"


@dataclass(frozen=True)
class Motion:
    """Outer-voice motion between note pairs index and index + 1."""
    index: int
    kind: str   # parallel5 | parallel8 | hidden5 | hidden8 | outward


def outer_voice_motion(melody: list[int], bass: list[int]) -> list[Motion]:
    """Parallel and hidden fifths and octaves, and outward contrary motion, of the melody against the bass, by
    music21's VoiceLeadingQuartet over consecutive pairs."""
    m = _m21()
    out = []
    for i in range(min(len(melody), len(bass)) - 1):
        try:
            q = m.voiceLeading.VoiceLeadingQuartet(
                m.pitch.Pitch(midi=melody[i]), m.pitch.Pitch(midi=melody[i + 1]),
                m.pitch.Pitch(midi=bass[i]), m.pitch.Pitch(midi=bass[i + 1]))
            checks = (("parallel5", q.parallelFifth), ("parallel8", q.parallelUnisonOrOctave),
                      ("hidden5", q.hiddenFifth), ("hidden8", q.hiddenOctave), ("outward", q.outwardContraryMotion))
            kind = next((k for k, f in checks if f()), None)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"cannot compare outer voices at {i}: {melody[i:i + 2]} over {bass[i:i + 2]}: {e}") from e
        if kind:
            out.append(Motion(i, kind))
    return out
