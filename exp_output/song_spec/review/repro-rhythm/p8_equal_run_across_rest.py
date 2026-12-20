"""p8: the equal-run count skips rests, so a breath between two phrases does not end a run, and melisma slots
count as notes. Shows the counts validate_rhythm reports for a few rhythms on the fixture's first line.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p8_equal_run_across_rest.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

tmp = Path(tempfile.mkdtemp())
lyr = tmp / "period.en.txt"
lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
L = staged.facts(lyr)
base = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
                 "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
        "rhythm": {"lines": [None, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]}}
for r in ["2 2 ~2 2 | 2 _2 ~4",      # two notes, a breath, then three: counted as 5 in a row
          "2 2 ~4 | 2 2 _2 ~2",      # a half-bar rest between: still 5
          "2 _2 2 2 | 2 ~6"]:        # a syllable held over a melisma counts as two notes
    a = {**base, "rhythm": {"lines": [{"rhythm": r}, base["rhythm"]["lines"][1]]}}
    v = [x for x in staged.validate_rhythm(L, a) if x.startswith("line 1")]
    print(f"{r:24s} ->", v)
