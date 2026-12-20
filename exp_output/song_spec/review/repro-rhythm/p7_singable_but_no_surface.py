"""p7: skeleton_unsingable says "singable", yet no surface at all passes validate_surface on that rhythm.

The new check models only the skeleton-presence rules. When a rhythm leaves no slack (one note per chord, no
misses allowed: fewer than 4 chords), the surface pitches are forced to the skeleton, and the other surface
rules (here: the leading tone must rise to the tonic or step down) can make every surface fail. The rhythm
stage cannot see it, so the surface stage stalls the way en_S1 did.

Line: 2/4, 3 bars, chords C | G | C (IAC), skeleton C5 | B4 | G4 (passes validate_skeleton), rhythm 4 | 4 | 4.
Brute force: every pitch 55-84 for each of the 3 notes through validate_surface.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p7_singable_but_no_surface.py
"""
import itertools
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

NAMES = {m: n for m in range(55, 85) for n in [["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][m % 12]
                                                + str(m // 12 - 1)]}
a = {"plan": {"meter": "2/4", "key": "C", "climax_line": 1, "lines": [{"bars": 3, "group": "A"}]},
     "harmony": {"lines": [{"chords": "C | G | C", "cadence": "IAC"}]},
     "skeleton": {"lines": [{"notes": "C5 | B4 | G4"}]},
     "rhythm": {"lines": [{"rhythm": "4 | 4 | 4"}]},
     "surface": {"lines": [{"pitches": ""}]}}
print("validate_skeleton:", staged.validate_skeleton([None], a))
row = staged.rhythm_slots(None, a)[0]
pts = staged.chord_points("2/4", "C | G | C", "C5 | B4 | G4")
print("skeleton_unsingable:", staged.skeleton_unsingable(row, pts, staged.beat_eighths("2/4")), "(None = singable)")
passing, reasons = [], Counter()
for ps in itertools.product(range(55, 85), repeat=3):
    a["surface"]["lines"][0]["pitches"] = " ".join(NAMES[m] for m in ps)
    v = staged.validate_surface([None], a)
    if not v:
        passing.append(ps)
    elif len(v) == 1:
        reasons[v[0].split(":")[1].strip()[:60]] += 1
print(f"surfaces passing validate_surface: {len(passing)} of {30 ** 3}")
print("single-violation failures by reason:", reasons.most_common(4))
