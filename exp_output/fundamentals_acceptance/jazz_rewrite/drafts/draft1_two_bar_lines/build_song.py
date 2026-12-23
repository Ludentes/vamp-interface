"""Build jazz_ru_v2.lead from explicit stage artifacts and run the staged composer's validators on them.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.jazz_rewrite.build_song
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_spec import staged as S  # noqa: E402

REL = "exp_output/fundamentals_acceptance/jazz_rewrite/umka_jazz_v2.ru.txt"
# name: (chords, cadence, skeleton, rhythm in eighths, pitches)
SLIP = "~1 2 1 2 1 2 1 2 2 ~2"          # groups of 3 (2+1) from the "and" of 1
SQUARE = "2 2 2 2 | 1 1 3 ~3"           # snap back
STRUT = "3 1 3 1 | 1 1 3 ~3"            # dotted strut, square
SMOOTH = "2 1 1 2 1 1 | 3 2 ~3"         # bridge
P = {
 "A": ("Gm7 | Am7b5 D7", "HC", "Bb4 | C5 D5", SLIP, "Bb4 G4 D5 Bb4 C5 A4 C5 D5"),
 "B": ("Cm7 F7 | Bbmaj7 D7", "HC", "G4 A4 | Bb4 A4", SQUARE, "G4 Bb4 A4 C5 Bb4 G4 A4"),
 "A'": ("Gm7 | Eb7 D7", "HC", "Bb4 | Eb5 A4", SLIP, "Bb4 G4 D5 Bb4 Eb5 C5 Bb4 A4"),
 "C": ("Am7b5 D7 | Gm6", "ii-V-I", "C5 A4 | G4", STRUT, "C5 D5 A4 C5 Bb4 A4 G4"),
 "C'": ("Am7b5 D7 | Gm6", "ii-V-I", "C5 A4 | G4", "3 1 3 1 | 1 1 5 ~1", "C5 D5 A4 C5 Bb4 A4 G4"),
 "E": ("Bbmaj7 | Cm7 F7", "HC", "D5 | D5 C5", SMOOTH, "D5 C5 D5 F5 D5 Eb5 D5 C5"),
 "F": ("Dm7 G7 | Cm7 F7", "HC", "C5 D5 | Bb4 A4", SMOOTH, "C5 Bb4 A4 D5 C5 A4 Bb4 A4"),
 "G": ("Ebmaj7 | Am7b5 D7", "HC", "G5 | D5 C5", SMOOTH, "G5 F5 Eb5 D5 C5 Bb4 D5 C5"),
}
FORM = ["A", "B", "A'", "C"] * 2 + ["E", "F", "E", "G"] + ["A", "B", "A'", "C'"]
KEYS = {8: "Bb", 12: "Gm"}
BPM, CLIMAX = 132, 12

lines = S.facts(REL)
a = {"style": "jazz_standard",
     "plan": {"meter": "4/4", "key": "Gm", "bpm": BPM, "climax_line": CLIMAX,
              "lines": [{"bars": 2, "group": g, **({"key": KEYS[i]} if i in KEYS else {})} for i, g in enumerate(FORM)]},
     "harmony": {"lines": [{"chords": P[g][0], "cadence": P[g][1]} for g in FORM]},
     "skeleton": {"lines": [{"notes": P[g][2]} for g in FORM]},
     "rhythm": {"lines": [{"rhythm": P[g][3]} for g in FORM]},
     "surface": {"lines": [{"pitches": P[g][4]} for g in FORM]}}
(HERE / "stages.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
for stage in ("plan", "harmony", "skeleton", "rhythm", "surface"):
    v = getattr(S, "validate_" + stage)(lines, a)
    print(f"validate_{stage}: {len(v)} violations")
    for x in v:
        print("  -", x)
text = S.assemble(lines, a, REL, "jazz_ru_v2").splitlines()
text[0] = "# jazz_ru_v2: rhythm first (rhythm.md), built by build_song.py from its stage tables"
(HERE / "jazz_ru_v2.lead").write_text("\n".join(text) + "\n", encoding="utf-8")
