"""Shared fixture for the staged.py probes: the two-line period from tests/music_spec/test_scorer.py."""
import copy
import sys
import tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="staged_probe_"))


def lyric(text: str, name="period.en.txt") -> Path:
    p = TMP / name
    p.write_text(text, encoding="utf-8")
    return p


PERIOD = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"
GOOD = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                 "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
        "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
        "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
        "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]},
        "surface": {"lines": [{"pitches": "C4 F4 E4 D4"}, {"pitches": "C4 F4 E4 D4 C4"}]}}


def good():
    return copy.deepcopy(GOOD)


def check_all(L, a, stages=None):
    out = {}
    for s in stages or staged.STAGES:
        out[s] = staged.VALIDATORS[s](L, a)
    return out
