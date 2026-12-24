"""The line rule (ACE loses the words of long, sparse lines) and guides that ComfyUI does not cut.
docs/research/2026-12-24-measure-repair.md"""
from types import SimpleNamespace as NS

import pytest

from scripts.music_symbolic import guide as G
from scripts.music_symbolic import lines as L


def notes(line, onsets, dur=0.5, kind="word"):
    return [NS(onset=o, dur=dur, line=line, kind=kind) for o in onsets]


def test_a_dense_short_line_passes():
    r = L.report(notes(0, [i * 0.5 for i in range(16)]), bpm=120)
    assert r["warnings"] == [] and r["lines"][0] == {"line": 1, "seconds": 4.0, "notes": 16, "notes_per_s": 4.0}


def test_a_long_line_warns():
    r = L.report(notes(0, range(0, 24)), bpm=120)               # 23.5 beats at 120 = 11.75 s, 2 notes a second
    assert len(r["warnings"]) == 1 and "line 1" in r["warnings"][0] and "11.8 s" in r["warnings"][0]


def test_a_sparse_line_warns():
    r = L.report(notes(0, range(0, 9)) + notes(1, [10 + i / 2 for i in range(12)]), bpm=50)   # line 1: 9 notes in 10.2 s
    assert len(r["warnings"]) == 1 and "line 1" in r["warnings"][0] and "0.88 notes per second" in r["warnings"][0]


def test_breaths_do_not_count():
    r = L.report(notes(-1, [0], kind="breath") + notes(0, [1, 2, 3, 4]), bpm=120)
    assert len(r["lines"]) == 1 and r["lines"][0]["notes"] == 4


def test_limits_themselves_pass():
    v = notes(0, [i * 1.0 for i in range(11)], dur=1.0)         # 11 notes, 11 beats at 60 = 11 s, 1 note a second
    assert L.report(v, bpm=60)["warnings"] == []


@pytest.mark.parametrize("n,want", [(3150545, 3168000), (3148800, 3148800), (1, 19200), (4854260, 4857600)])
def test_guide_length_is_whole_codes_and_tokens(n, want):
    assert G.whole_length(n) == want and want % (1920 * 10) == 0
