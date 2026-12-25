"""Build the jingle's lead sheet from its stage tables and run the staged composer's validators.
Usage (repo root): .venv-music/bin/python exp_output/pipeline_runs/2026-12-25-jingle/scripts/build_song.py [v1]   (default v2)"""
import json, sys  # noqa: E401
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(REPO))
from scripts.music_spec import staged as S  # noqa: E402
V = sys.argv[1] if len(sys.argv) > 1 else "v2"; V1 = V == "v1"
REL = f"exp_output/pipeline_runs/2026-12-25-jingle/lyrics/umka_jingle_{V}.ru.txt"; NAME = f"jingle_{V}"; D = REPO / "exp_output/pipeline_runs/2026-12-25-jingle/drafts"
P = {
 # v2: "весь музей" and the name on longer notes, because the covers of v1 blurred them
 # long, swung pickup, two notes: the same figure three times, a step higher each time; then short short long
 "A": ("G6 | Am7 | Bm7 | Am7 D7", "HC", "G4 | A4 | B4 | C5 D5", "3 1 2 2 | 3 1 2 2 | 3 1 2 2 | " + ("1 1 3 ~3" if V1 else "2 2 3 ~1"),
       "G4 A4 B4 G4 A4 B4 C5 A4 B4 C5 D5 B4 C5 A4 D5"),
 # the question slips against the beat in groups of three; the name falls a third, first high, then home
 "B": ("G6 | C6 | Am7 D7 | G6", "ii-V-I", "B4 | C5 | E5 C5 | G4", "~1 2 1 2 1 2 1 3 2 ~1 | " + ("3 2 ~3 | 3 3 ~2" if V1 else "4 2 ~2 | 4 3 ~1"),
       "B4 G4 D5 B4 C5 A4 C5 A4 E5 C5 B4 G4"),
}
FORM = ["A", "B"]; lines = S.facts(REL)
a = {"style": "jazz_standard",
     "plan": {"meter": "4/4", "key": "G", "bpm": 144, "climax_line": 2, "lines": [{"bars": 4, "group": g} for g in FORM]},
     "harmony": {"lines": [{"chords": P[g][0], "cadence": P[g][1]} for g in FORM]},
     "skeleton": {"lines": [{"notes": P[g][2]} for g in FORM]},
     "rhythm": {"lines": [{"rhythm": P[g][3]} for g in FORM]},
     "surface": {"lines": [{"pitches": P[g][4]} for g in FORM]}}
(D / f"{NAME}.stages.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
for stage in ("plan", "harmony", "skeleton", "rhythm", "surface"):
    v = getattr(S, "validate_" + stage)(lines, a); print(f"validate_{stage}: {len(v)} violations")
    for x in v: print("  -", x)
(D / f"{NAME}.lead").write_text(S.assemble(lines, a, REL, NAME) + "\n", encoding="utf-8")
