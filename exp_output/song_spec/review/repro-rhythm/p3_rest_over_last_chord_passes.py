"""p3: a rhythm that rests over the line's last chord passes the new rhythm check, and a surface on it passes
validate_surface, whenever the miss budget (a quarter of the chords) is not yet spent.

The commit message and the handbook (Stage 4, "Leave room for the skeleton") say a rest over the last chord
makes the line unsingable. That holds for en_S1 line 6 only because its other chords had already used the
budget. Here the test fixture's second line (C F | G C, skeleton E4 F4 | D4 C4, PAC) is sung "~2 2 2 2 | 3 ~5":
the closing C4 is sung over G and the C chord sounds under a rest.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p3_rest_over_last_chord_passes.py
"""
import copy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

tmp = Path(tempfile.mkdtemp())
lyr = tmp / "period.en.txt"
lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
              "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
     "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
     "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
     "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 3 ~5"}]},
     "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "E4 F4 D4 C4"}]}}
L = staged.facts(lyr)
row = staged.rhythm_slots(L, a)[1]
pts = staged.chord_points("4/4", "C F | G C", "E4 F4 | D4 C4")
print("chord points:", pts)
print("rhythm slots:", row)
print("skeleton_unsingable ->", staged.skeleton_unsingable(row, pts, 2), "(None = singable)")
for stage in staged.STAGES:
    print(f"{stage:9s}", staged.VALIDATORS[stage](L, copy.deepcopy(a)))
print("=> the final C chord (eighth 12) sounds under a rest; C4 is sung over G at eighth 8.")
