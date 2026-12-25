import json

from playground.server import report, serve
from playground.server.tests.test_server import answer, call, post, rows, site  # noqa: F401

KEY = {"p1": {"sides": {"voice": "plain"}, "song": "blues"}, "s1": {"sides": {"voice": "soft"}, "song": "blues"},
       "p2": {"sides": {"voice": "plain"}, "song": "jazz"}, "s2": {"sides": {"voice": "soft"}, "song": "jazz"},
       "g1": {"sides": {}, "genre": "funk", "guide": "voice alone"}}
n = iter(range(10**6))


def pair(a, b, chosen, repeat=False):
    return answer(f"cccccc{next(n):04d}", kind="pair", question="voice", answer=chosen, detail={"a": a, "b": b, "repeat": repeat, "on": "headphones"})


def genre(chosen):
    return answer(f"dddddd{next(n):04d}", kind="genre", question="genre", answer=chosen, detail={"take": "g1", "on": "laptop"})


def text(site, tmp_path):
    (tmp_path / "key.json").write_text(json.dumps(KEY))
    return report.report(site[1], tmp_path / "key.json")


def test_one_person_is_one_vote_however_many_rounds(site, tmp_path):
    post(site[0], pair("p1", "s1", "p1"), pair("s2", "p2", "p2"), pair("p1", "s1", "s1"), listener="1" * 32)      # plain twice, soft once
    post(site[0], pair("p1", "s1", "same"), listener="2" * 32)
    post(site[0], pair("s1", "p1", "s1"), listener="3" * 32)
    assert "| voice | plain | 1 | soft | 1 | 1 | 1.00 | - |" in text(site, tmp_path)


def test_the_hidden_repeat_is_no_vote_but_shows_steadiness(site, tmp_path):
    post(site[0], pair("p1", "s1", "p1"), pair("s1", "p1", "p1", repeat=True), listener="1" * 32)
    post(site[0], pair("p1", "s1", "p1"), pair("s1", "p1", "s1", repeat=True), listener="2" * 32)
    assert "| voice | plain | 2 | soft | 0 | 0 | 0.50 | 1 of 2 |" in text(site, tmp_path)


def test_genres_are_counted_by_guide(site, tmp_path):
    post(site[0], genre("funk"), listener="1" * 32); post(site[0], genre("none"), listener="2" * 32); post(site[0], genre("rock"), listener="3" * 32)
    assert "| funk | voice alone | 1 of 3 | funk 1, none 1, rock 1 |" in text(site, tmp_path)


def test_answers_without_a_key_are_told(site, tmp_path):
    post(site[0], pair("xx", "yy", "xx"))
    assert "1 answers are about recordings that the key does not know" in text(site, tmp_path)
