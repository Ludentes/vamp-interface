"""Ranking of takes: a skipped line, a lost product name and a hole in the sound come before any fine score."""
import numpy as np
import pytest

from scripts.music_eval.rank import dropouts, rank


def take(label, lost=(), same=(), skipped=0, right=0.9, failed=(), drops=0):
    return {"label": label, "dropouts": drops, "gates": {"checks": {f: {"tier": "gate", "pass": False} for f in failed}},
            "dims": {"intelligibility": {"lost_words": list(lost), "same_sound_words": list(same)},
                     "completeness": {"skipped_lines": skipped}, "melody": {"notes_right": right}}}


def order(ts, name=("умке", "умку")):
    return [r["label"] for r in rank(ts, name)]


def test_order_of_faults():
    ts = [take("skip", skipped=1, right=1.0), take("name", lost=["умку"], right=1.0), take("hole", drops=2, right=1.0),
          take("gate", failed=["melody_notes"], right=0.7), take("words", lost=["и", "за"], right=0.95), take("good", lost=["и"], right=0.8)]
    assert order(ts) == ["good", "words", "gate", "hole", "name", "skip"]


def test_tune_decides_between_equal_words():
    assert order([take("a", right=0.8), take("b", right=0.9)]) == ["b", "a"]


def test_a_word_that_only_looks_lost_costs_nothing():
    a = take("a", lost=["умке"], same=["умке"], right=0.9)
    assert order([take("b", lost=["и"], right=0.95), a]) == ["a", "b"]


def test_one_of_two_lost_places_is_still_a_loss():
    assert rank([take("a", lost=["умке", "умке"], same=["умке"])], ["умке"])[0]["name_lost"] == 1


def test_old_results_are_refused():
    t = take("a")
    del t["dims"]["melody"]["notes_right"]
    with pytest.raises(ValueError, match="score.*again"):
        rank([t], [])


def test_dropouts_counts_holes_before_the_end_only():
    sr = 8000
    x = 0.3 * np.sin(np.arange(20 * sr) * 0.3)
    assert dropouts(x, sr, 18) == 0
    x[5 * sr:int(5.3 * sr)] = 0
    x[8 * sr:int(8.05 * sr)] = 0        # too short to hear as a hole
    x[int(18.5 * sr):19 * sr] = 0       # after the last sung note
    assert dropouts(x, sr, 18) == 1
