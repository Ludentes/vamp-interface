"""The English song's texts, and what the lessons say about it."""
import json
import re
from pathlib import Path

import pytest

from playground.pipeline import make_song
from playground.pipeline.export import resolve
from playground.pipeline.run_record import parse_step

PUBLIC = Path(__file__).resolve().parents[2] / "public"
WORK = make_song.WORKS / "umka-jazz-en"
ENGLISH = PUBLIC / "songs/umka-jazz-en/song.json"
LESSONS = {n: json.loads((PUBLIC / f"lessons/{n}.json").read_text(encoding="utf-8")) for n in ("home", "dominant", "syncopation")}
STEPS = {md.stem.split("_", 1)[1]: parse_step(md.read_text(encoding="utf-8"))
         for folder in ("steps", "final") for md in (WORK / folder).glob("*.md")}


def plain(text):
    """Lyrics as words: no syllable or stress marks, no punctuation."""
    text = re.sub(r"(?<=\w)[-+](?=[\w+])|\+", "", text)
    return " ".join(re.findall(r"[a-z]+(?:['’][a-z]+)?", text.lower().replace("’", "'").replace("'em", "em")))


def lyrics():
    recipe = make_song.load_recipe("umka-jazz-en")
    lines = recipe.lyrics.read_text(encoding="utf-8").splitlines()
    return plain(" ".join(line for line in lines if line and not line.startswith(("#", "lang", "["))))


def en(node):
    if isinstance(node, dict):
        if isinstance(node.get("en"), str):
            yield node["en"]
        for value in node.values():
            yield from en(value)
    elif isinstance(node, list):
        for value in node:
            yield from en(value)


def test_every_step_of_the_russian_song_has_an_english_one():
    russian = json.loads((PUBLIC / "songs/umka-jazz/song.json").read_text(encoding="utf-8"))
    assert set(STEPS) == {s["id"] for s in russian["steps"]}
    for step in STEPS.values():
        assert step["why"]["en"] and 1 <= len(step["alternatives"]) <= 2
        text = " ".join([step["chosen"]["en"], step["why"]["en"], *[a["what"]["en"] + a["effect"]["en"]
                                                                   for a in step["alternatives"]]])
        assert not re.search(r"[«»\"]|[а-яё]", text, re.I)
        assert not re.search(r"this listener|earlier|previous version|rejected|critic|reviewer", text, re.I)


@pytest.mark.parametrize("step,words", [
    ("idea_and_form", ["Rise, museum! Shine, museum!"]),
    ("rhythm_picture", ["Rise, museum! Shine, museum!", "Rise", "Shine"]),
    ("lyrics", ["Umka’s tablet runs the show", "Portraits talk when you’re around", "Videos keep right on rolling",
                "Umka wakes them all for you"]),
    ("melody", ["show", "sound", "through", "go", "around", "you", "misses", "story", "museum"]),
])
def test_the_words_the_steps_quote_are_the_words_sung(step, words):
    quoted = " ".join([STEPS[step]["chosen"]["en"], STEPS[step]["why"]["en"],
                       *[a["what"]["en"] for a in STEPS[step]["alternatives"]]])
    for word in words:
        assert word in quoted and f" {plain(word)} " in f" {lyrics()} ", word


LYRIC_QUOTES = {"home": {"you", "go"}, "dominant": {"wakes them", "see ’em"}, "syncopation": {"Rise", "Shine"}}


@pytest.mark.parametrize("name", LESSONS)
def test_the_lessons_name_both_songs_and_quote_the_english_words(name):
    lesson = LESSONS[name]
    assert lesson["song"] == {"en": "umka-jazz-en", "ru": "umka-jazz"}
    assert not any(re.search("[а-яё]", text, re.I) for text in en(lesson))
    quoted = set(re.findall(r"“([^”]+)”", " ".join(en(lesson)))) - {"one", "Home", "Volume", "in E minor"}   # those are no lyrics
    assert quoted == LYRIC_QUOTES[name]


def test_the_lessons_claims_name_no_word_of_either_language():
    """One claim serves both songs: they share their music, not their words."""
    for lesson in LESSONS.values():
        assert not any(isinstance(c["value"], str) and re.search("[а-яё]", c["value"], re.I)
                       for block in lesson["explanation"] for c in block["claims"])


def exported():
    return json.loads(ENGLISH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", LESSONS)
def test_every_claim_holds_in_the_english_song(name):
    song = exported()
    for block in LESSONS[name]["explanation"]:
        for claim in block["claims"]:
            assert resolve(song, claim["from"]) == claim["value"], claim["from"]


def test_the_quoted_words_are_sung_where_the_lessons_say():
    melody = exported()["variants"][0]["melody"]
    said = lambda start, end: [n["syllable"].lower().strip("'’,!.?:") for n in melody if start <= n["onset_q"] < end]
    assert said(8, 9) == ["rise"] and said(11.5, 12) == ["shine"]                  # after a beat, and just before one
    assert said(37, 38) == ["go"] and said(133, 135) == ["you"]                    # the last notes of the first and last verse
    assert said(130, 132) == ["wakes", "them"] and said(125, 127)[0] == "see"    # under the changed chord, and before


def test_the_score_spells_the_words_with_their_apostrophes():
    for variant in exported()["variants"]:
        sung = [n["syllable"] for n in variant["melody"]]
        assert {"you’re", "it’s", "’em"} <= set(sung) and not {"youre", "its", "em"} & set(sung)
