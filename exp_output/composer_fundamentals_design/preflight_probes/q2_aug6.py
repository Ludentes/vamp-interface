"""Pre-flight probe q2 (F3): does music21 call Ab-C-Eb-Gb (our spelling of "Ab7") a German sixth, or only
Ab-C-Eb-F#? Also romanNumeralFromChord's figure for both spellings in C. Decides whether harmony must respell the
m7 as an A6 (context rule) before asking music21's isGermanAugmentedSixth.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/preflight_probes/q2_aug6.py"""
import json, pathlib
from music21 import chord, key, roman
out = {}
for name, pitches in [("Ab7 as written (Gb)", ["A-3", "C4", "E-4", "G-4"]), ("Ger6 (F#)", ["A-3", "C4", "E-4", "F#4"]),
                      ("It6 (Ab C F#)", ["A-3", "C4", "F#4"]), ("Fr6 (Ab C D F#)", ["A-3", "C4", "D4", "F#4"]),
                      ("Db7 as written (Cb)", ["D-3", "F3", "A-3", "C-4"])]:
    c = chord.Chord(pitches)
    rn = roman.romanNumeralFromChord(c, key.Key("C"))
    out[name] = {"isGerman": c.isGermanAugmentedSixth(), "isItalian": c.isItalianAugmentedSixth(),
                 "isFrench": c.isFrenchAugmentedSixth(), "isDominantSeventh": c.isDominantSeventh(),
                 "rn_figure_in_C": rn.figure}
    print(name, out[name])
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
