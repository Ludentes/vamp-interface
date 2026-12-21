"""Design probe d4: the two mechanisms the thin harmony layer relies on.
(a) applied chord = the chord read in the key of the next chord (music21 romanNumeralFromChord in a derived key);
(b) Roman numerals in a modal Key (F dorian, D mixolydian) from spelled chords;
(c) cost of a precomputed Metre weight table from music21 beatStrength.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/probes/d4_applied_target_and_modes.py"""
import json, pathlib, time
from music21 import roman, chord, key, meter, stream, note
out = {}
def rn(pitches, k, **kw):
    return roman.romanNumeralFromChord(chord.Chord(pitches), k, **kw).figure
C = key.Key("C")
cases = {  # chord, next chord's root and mode, expected figure in the target key
    "D7 -> G": ("D4 F#4 A4 C5", ("G", "major")), "E7 -> Am": ("E4 G#4 B4 D5", ("A", "minor")),
    "A7 -> Dm": ("A3 C#4 E4 G4", ("D", "minor")), "C7 -> F": ("C4 E4 G4 B-4", ("F", "major")),
    "F#dim7 -> G": ("F#4 A4 C5 E-5", ("G", "major")), "Eb (goes to Cm, not applied)": ("E-4 G4 B-4", ("C", "minor")),
    "Bb in Bb going to Eb": ("B-3 D4 F4", ("E-", "major")),
}
out["applied"] = {}
for name, (p, (t, m)) in cases.items():
    out["applied"][name] = {"in_C": rn(p, C), "in_target": rn(p, key.Key(t, m))}
F_dor = key.Key("F", "dorian"); D_mix = key.Key("D", "mixolydian")
out["modal"] = {"F dorian: Fm7": rn("F4 A-4 C5 E-5", F_dor), "F dorian: Bb7": rn("B-3 D4 F4 A-4", F_dor),
                "F dorian: Db7": rn("D-4 F4 A-4 C-5", F_dor), "F dorian: Dm7 (Dorian 6th root)": rn("D4 F4 A4 C5", F_dor),
                "D mixolydian: C": rn("C4 E4 G4", D_mix), "D mixolydian: D7": rn("D4 F#4 A4 C5", D_mix),
                "F dorian scale": [p.name for p in F_dor.getPitches()]}
t0 = time.perf_counter()
tables = {}
for ts in ["2/4", "3/4", "4/4", "6/8", "12/8", "3+2/4", "2+2+3/8"]:
    m = stream.Measure(); tsig = meter.TimeSignature(ts); m.append(tsig)
    step = 1 / 12  # 48th of a whole... a twelfth of a quarter: sixteenths and triplet eighths both on it
    q = tsig.barDuration.quarterLength
    for k in range(int(round(q / step))):
        m.append(note.Note("C4", quarterLength=step))
    tables[ts] = len({round(n.beatStrength, 5) for n in m.notes})
out["metre_table_seconds"] = round(time.perf_counter() - t0, 3)
out["metre_levels"] = tables
print(json.dumps(out, indent=1))
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
