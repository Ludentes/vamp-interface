import json

import numpy as np
import pytest
import soundfile as sf

from playground.pipeline import make_choose as mc

RATE = 48000


@pytest.fixture
def setup(tmp_path):
    t = np.arange(RATE * 6) / RATE
    for side, level in (("a", 0.05), ("b", 0.4)):
        for seed in (1, 2):
            sf.write(tmp_path / f"{side}_s{seed}.flac", np.stack([level * np.sin(2 * np.pi * (300 + seed) * t)] * 2, 1), RATE)
    questions = {"pairs": [{"id": "voice", "sides": ["plain", "soft"], "songs": [{"song": "blues", "from": 1, "to": 5, "seeds": [1, 2], "takes": ["a_s{seed}.flac", "b_s{seed}.flac"]}]}],
                 "genres": {"choices": ["funk"], "from": 1, "to": 5, "seeds": [1], "guides": {"a": "with chords"}, "take": "{guide}_s{seed}.flac"}}
    return tmp_path, questions


def test_excerpts_are_equally_long_and_loud(setup):
    root, questions = setup
    mc.make(questions, root, root / "out", root / "key.json")
    import pyloudnorm
    files = sorted((root / "out").glob("*.m4a"))
    assert len(files) == 4                       # the genre take is the same excerpt as one side of a pair
    levels = []
    for f in files:
        x, rate = mc.decode(f)
        assert abs(len(x) / rate - 4) < 0.05
        levels.append(pyloudnorm.Meter(rate).integrated_loudness(x))
    assert max(levels) - min(levels) < 0.3


def test_the_page_is_not_told_which_side_is_which(setup):
    root, questions = setup
    mc.make(questions, root, root / "out", root / "key.json")
    page = (root / "out/index.json").read_text()
    assert not any(word in page for word in ("plain", "soft", "a_s1", "with chords"))
    index, key = json.loads(page), json.loads((root / "key.json").read_text())
    take = index["pairs"][0]["takes"][0]
    assert {key[take[x]]["sides"]["voice"]["label"] for x in "xy"} == {"plain", "soft"}
    assert key[index["genres"]["takes"][0]]["genre"] == "funk"


def test_a_missing_take_stops_and_keeps_what_was_there(setup):
    root, questions = setup
    mc.make(questions, root, root / "out", root / "key.json")
    before = sorted(p.name for p in (root / "out").iterdir())
    (root / "b_s2.flac").unlink()
    with pytest.raises(FileNotFoundError):
        mc.make(questions, root, root / "out", root / "key.json")
    assert sorted(p.name for p in (root / "out").iterdir()) == before


def test_excerpts_of_dropped_questions_are_removed(setup):
    root, questions = setup
    mc.make(questions, root, root / "out", root / "key.json")
    questions["pairs"][0]["songs"][0]["seeds"] = [1]
    mc.make(questions, root, root / "out", root / "key.json")
    assert len(list((root / "out").glob("*.m4a"))) == 2


def test_the_key_still_knows_a_question_that_is_no_longer_asked(setup):
    root, questions = setup
    mc.make(questions, root, root / "out", root / "key.json")
    shared = json.loads((root / "out/index.json").read_text())["genres"]["takes"][0]
    mc.make({**questions, "pairs": []}, root, root / "out", root / "key.json")
    entry = json.loads((root / "key.json").read_text())[shared]
    assert entry["genre"] == "funk" and entry["sides"]["voice"] == {"side": 0, "label": "plain"}
