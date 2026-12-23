"""Build jazz_ru_v6.lead from explicit stage artifacts and run the staged composer's validators on them.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.jazz_rewrite.build_song_v6 [square]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_spec import staged as S  # noqa: E402

REL = "exp_output/fundamentals_acceptance/jazz_rewrite/umka_jazz_v6.ru.txt"
SQ = len(sys.argv) > 1 and sys.argv[1] == "square"   # the "change one thing" contrast: accents on the beat
NAME = "jazz_ru_v6_square" if SQ else "jazz_ru_v6"
SLIP = "2 2 2 2 | 1 1 3 2 ~1" if SQ else "~1 2 1 2 1 2 1 3 2 ~1"   # square / groups of 3 (2+1) from the "and" of 1
SNAP = "2 2 2 2 | 1 1 3 ~3"              # the answer: four quarters, then short short long
STRUT = "3 1 3 1 | 1 1 3 ~3"             # the closing answer: dotted, still square
SMOOTH = "2 1 1 2 1 1 | 3 2 ~3"          # bridge, long-short-short, all accents on 1 and 3
# group: (chords, cadence, skeleton, rhythm in eighths, pitches); a 4-bar line = displaced half | square half
P = {
 "A": ("Gm7 | Am7b5 D7 | Cm7 F7 | Bbmaj7 D7", "HC", "Bb4 | C5 A4 | G4 A4 | Bb4 D5", f"{SLIP} | {SNAP}",
       "Bb4 G4 D5 Bb4 C5 A4 Bb4 A4 | Bb4 G4 C5 A4 Bb4 A4 D5"),
 "B": ("Gm7 | Eb7 D7 | Am7b5 D7 | Gm6", "ii-V-I", "Bb4 | Bb4 A4 | C5 A4 | G4", f"{SLIP} | {STRUT}",
       "Bb4 G4 D5 Bb4 Eb5 C5 Bb4 A4 | C5 A4 D5 A4 Bb4 A4 G4"),
 "E": ("Bbmaj7 | Cm7 F7 | Ebmaj7 | Cm7 F7", "HC", "D5 | D5 C5 | Eb5 | Bb4 A4", f"{SMOOTH} | {SMOOTH}",
       "D5 C5 D5 F5 D5 Eb5 D5 C5 | Eb5 D5 Eb5 G5 Eb5 Bb4 Bb4 A4"),
 "E'": ("Bbmaj7 | Cm7 F7 | Ebmaj7 | Am7b5 D7", "HC", "D5 | D5 C5 | Eb5 | C5 A4", f"{SMOOTH} | {SMOOTH}",
        "D5 C5 D5 F5 D5 Eb5 D5 C5 | Eb5 D5 Eb5 G5 Eb5 Bb4 C5 A4"),
}
NAME_CLOSE = "2 2 3 1 | 1 1 3 ~3"        # the last answer: two even notes on the product name, which 3 + 1 blurs into the next word
P["B'"] = (*P["B"][:3], f"{SLIP} | {NAME_CLOSE}", P["B"][4])   # the pitches of B; it ends the song
FORM = ["A", "B", "A", "B", "E", "E'", "A", "B'"]
KEYS = {4: "Bb", 6: "Gm"}
BPM, CLIMAX = 132, 5

lines = S.facts(REL)
a = {"style": "jazz_standard",
     "plan": {"meter": "4/4", "key": "Gm", "bpm": BPM, "climax_line": CLIMAX,
              "lines": [{"bars": 4, "group": g, **({"key": KEYS[i]} if i in KEYS else {})} for i, g in enumerate(FORM)]},
     "harmony": {"lines": [{"chords": P[g][0], "cadence": P[g][1]} for g in FORM]},
     "skeleton": {"lines": [{"notes": P[g][2]} for g in FORM]},
     "rhythm": {"lines": [{"rhythm": P[g][3]} for g in FORM]},
     "surface": {"lines": [{"pitches": P[g][4]} for g in FORM]}}
(HERE / f"{NAME}.stages.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
for stage in ("plan", "harmony", "skeleton", "rhythm", "surface"):
    v = getattr(S, "validate_" + stage)(lines, a)
    print(f"validate_{stage}: {len(v)} violations")
    for x in v:
        print("  -", x)
text = S.assemble(lines, a, REL, NAME).splitlines()
text[0] = f"# {NAME}: rhythm first (rhythm.md), built by build_song_v6.py from its stage tables"
(HERE / f"{NAME}.lead").write_text("\n".join(text) + "\n", encoding="utf-8")
