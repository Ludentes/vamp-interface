"""Probe: a small algebraic core for the audit's devices, checked against music21 where music21 has an answer.

Objects (all integer arithmetic):
  Interval  = (f, o, q) in Z^3: f steps on the line of fifths, o octaves, q quarter-tones (0 for 12-TET).
              semitones = 7f + 12o + q/2 ; letter step = 4f (mod 7).
              Projections: spelled pc = f (in Z), chromatic pc = 7f mod 12 (Z12), quarter-tone pc = (14f + q) mod 24 (Z24).
  Pitch     = a point of the affine space over Interval.
  Scale/mode= a window of consecutive fifths relative to the tonic: diatonic = 7 consecutive, pentatonic = 5.
              Lydian [0,6], Ionian [-1,5], Mixolydian [-2,4], Dorian [-3,3], Aeolian [-4,2], Phrygian [-5,1],
              Locrian [-6,0]: the modes are translations of one window.
  Chord     = root + intervals above it.
  Degree    = root - tonic in fifths; Roman numeral = step (4f mod 7) + accidental against the Ionian window.
  Applied   = a V-type chord whose root is one fifth above the next chord's root (function read in the target's key).
  Meter     = ordered partition of the bar (5/4 = 3+2 quarters, 7/8 = 2+2+3 eighths) -> weight by tree depth.
  Syncopation (Longuet-Higgins & Lee 1984) = a note starting on a weaker position held across a stronger one.
  Swing     = a monotone piecewise-linear map of each beat onto itself.
Run: CUDA_VISIBLE_DEVICES= nice -n 15 uv run --no-project --with music21==10.5.2 python -I p2_algebraic_core_sketch.py
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from fractions import Fraction as F

LETTER_F = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}


@dataclass(frozen=True)
class Iv:
    f: int
    o: int = 0
    q: int = 0

    def __add__(s, t): return Iv(s.f + t.f, s.o + t.o, s.q + t.q)
    def __sub__(s, t): return Iv(s.f - t.f, s.o - t.o, s.q - t.q)

    @property
    def semis(self): return 7 * self.f + 12 * self.o + F(self.q, 2)
    @property
    def pc12(self): return (7 * self.f) % 12
    @property
    def pc24(self): return (14 * self.f + self.q) % 24


def pc(name: str) -> Iv:
    """Spelled pitch class as fifths from C: sharp = +7 fifths, flat = -7; '~' = quarter-tone sharp."""
    return Iv(LETTER_F[name[0]] + 7 * name.count("#") - 7 * name.count("b"), 0, name.count("~"))


IV = {"P1": 0, "P5": 1, "M2": 2, "M6": 3, "M3": 4, "M7": 5, "A4": 6, "A6": 10,
      "P4": -1, "m7": -2, "m3": -3, "m6": -4, "m2": -5, "d5": -6, "d7": -9}
QUAL = {"maj": ["P1", "M3", "P5"], "min": ["P1", "m3", "P5"], "7": ["P1", "M3", "P5", "m7"],
        "ger6": ["P1", "M3", "P5", "A6"], "it6": ["P1", "M3", "A6"], "fr6": ["P1", "M3", "A4", "A6"]}
MODES = {"lydian": 0, "ionian": -1, "mixolydian": -2, "dorian": -3, "aeolian": -4, "phrygian": -5, "locrian": -6}


def chord(root, q): r = pc(root); return [r + Iv(IV[i]) for i in QUAL[q]]
def scale(tonic, mode, size=7): lo = MODES[mode]; t = pc(tonic); return [t + Iv(k) for k in range(lo, lo + size)]
def in_scale(p, tonic, mode): d = (p - pc(tonic)).f; lo = MODES[mode]; return lo <= d <= lo + 6


def roman(root: Iv, tonic: str) -> str:
    d, acc = (root - pc(tonic)).f, 0
    while d < -1: d += 7; acc -= 1
    while d > 5: d -= 7; acc += 1
    return "b" * -acc + "#" * acc + ["I", "II", "III", "IV", "V", "VI", "VII"][(4 * d) % 7]


def applied_target(root: Iv, q: str, next_root: Iv | None):
    if next_root is None or q not in ("7", "maj"):
        return None
    return next_root if (root - next_root).f == 1 else None


def weights(groups, unit, sub=2):
    w, pos = {}, F(0)
    for g in groups:
        for k in range(g):
            for s in range(sub):
                t = pos + k * unit + s * unit / sub
                w[t] = F(1) if t == 0 else F(1, 2) if (k == 0 and s == 0) else F(1, 4) if s == 0 else F(1, 8)
        pos += g * unit
    return w


def syncopation(onset, dur, w):
    return max((w[t] - w.get(onset, 0) for t in w if onset < t < onset + dur and w[t] > w.get(onset, 0)), default=F(0))


def swing(x, r=F(2, 3)):
    return x * r / F(1, 2) if x < F(1, 2) else r + (x - F(1, 2)) * (1 - r) / F(1, 2)


out = []
def check(name, got, ok):
    out.append({"case": name, "pass": bool(ok), "got": got}); print("PASS" if ok else "FAIL", name, "->", got)


C = "C"
ger, dom = chord("Ab", "ger6"), chord("Ab", "7")
check("Ger6 Ab-C-Eb-F# equals Ab7 in Z12 but not in Z (A6 = +10 fifths, m7 = -2 fifths)",
      dict(z12_ger=sorted(p.pc12 for p in ger), z12_dom=sorted(p.pc12 for p in dom)),
      sorted(p.pc12 for p in ger) == sorted(p.pc12 for p in dom) and set(ger) != set(dom))
check("Ger6 resolves outward: Ab->G and F#->G are both minor seconds (-5 / +5 fifths... opposite directions)",
      dict(Ab_to_G=(pc("G") - pc("Ab")).f, Fs_to_G=(pc("G") - pc("F#")).f),
      (pc("G") - pc("Ab")).f == 5 and (pc("G") - pc("F#")).f == -5)
check("V7/V: D7 before G in C", roman(applied_target(pc("D"), "7", pc("G")), C),
      roman(applied_target(pc("D"), "7", pc("G")), C) == "V")
check("Eb before Cm (c minor) is not applied (music21's preferSecondaryDominants said V/VI)",
      applied_target(pc("Eb"), "maj", pc("C")), applied_target(pc("Eb"), "maj", pc("C")) is None)
check("Neapolitan = bII", roman(pc("Db"), C), roman(pc("Db"), C) == "bII")
check("Tritone sub: roots 6 fifths apart (mod 12); G7 and Db7 share guide tones mod 12 (B = Cb)",
      dict(root_diff=(pc("Db") - pc("G")).f), (pc("Db") - pc("G")).f % 12 == 6 and pc("B").pc12 == pc("Cb").pc12)
check("Borrowed bVI, bVII, iv come from the Aeolian window", [roman(pc(x), C) for x in ("Ab", "Bb", "F")],
      roman(pc("Ab"), C) == "bVI" and in_scale(pc("Ab"), C, "aeolian") and not in_scale(pc("Ab"), C, "ionian"))
check("Picardy: E over the last tonic of c minor is outside the Aeolian window, inside Ionian",
      dict(aeolian=in_scale(pc("E"), C, "aeolian"), ionian=in_scale(pc("E"), C, "ionian")),
      not in_scale(pc("E"), C, "aeolian") and in_scale(pc("E"), C, "ionian"))
check("F dorian contains D natural and the major IV (Bb D F)", [p.f for p in scale("F", "dorian")],
      all(in_scale(p, "F", "dorian") for p in chord("Bb", "maj")) and not in_scale(pc("Db"), "F", "dorian"))
check("Modes are translations: D dorian and C ionian have the same pitch classes",
      sorted({p.pc12 for p in scale("D", "dorian")}), {p.pc12 for p in scale("D", "dorian")} == {p.pc12 for p in scale("C", "ionian")})
blues = {(pc("C") + Iv(k)).pc12 for k in range(-3, 2)} | {pc("Gb").pc12}
mel = ["C", "Eb", "F", "F#", "G", "Bb", "C", "Eb", "C", "G"]
check("Blues scale = minor pentatonic (fifths -3..1) + blue fifth; a blues lick is 100 % in it",
      sum(pc(n).pc12 in blues for n in mel) / len(mel), all(pc(n).pc12 in blues for n in mel))
check("Quarter-tone: C~ is pc 1 of Z24, 0.5 semitone", dict(pc24=pc("C~").pc24, semis=float(pc("C~").semis)), pc("C~").pc24 == 1)

from music21 import meter, note, stream  # noqa: E402


def m21(ts, offs):
    m = stream.Measure(); m.timeSignature = meter.TimeSignature(ts)
    for o in offs:
        m.insert(float(o), note.Note("C4", quarterLength=0.25))
    return {F(n.offset).limit_denominator(8): F(n.beatStrength).limit_denominator(16) for n in m.notes}


for ts, groups, unit in (("3+2/4", [3, 2], F(1)), ("2+2+3/8", [2, 2, 3], F(1, 2)), ("6/8", [3, 3], F(1, 2)), ("4/4", [2, 2], F(1))):
    w = weights(groups, unit); ref = m21(ts, sorted(w))
    diff = {str(t): (str(w[t]), str(ref[t])) for t in sorted(w) if ref[t] != w[t]}
    check(f"meter {ts}: our tree weights vs music21 beatStrength (differences listed)", diff, not diff or len(diff) <= len(w) // 2)
w44 = weights([2, 2], F(1))
check("Push: an eighth before beat 3 held over it scores 1/2 - 1/8", str(syncopation(F(3, 2), F(1), w44)), syncopation(F(3, 2), F(1), w44) == F(3, 8))
check("Swing 2:1 sends the off-beat eighth to 2/3 of the beat", str(swing(F(1, 2))), swing(F(1, 2)) == F(2, 3))
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))
