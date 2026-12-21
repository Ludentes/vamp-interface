"""Harmony theory on music21: declared keys, chord readings, cadences and melody rules.

This module and `meter` are the only places music21 enters the composer (composer-fundamentals design,
`docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md`, *Boundaries*). Validators, scorers and the
renderer ask `harmony`; they never import music21. music21 is imported lazily (`_m21`), and every music21 exception
raised here is re-raised as a ValueError naming our input.

The key is always the declared one (plan, lead sheet, sidecar): music21's key finder is never called here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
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
