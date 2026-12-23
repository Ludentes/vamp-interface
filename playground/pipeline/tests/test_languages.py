"""Both languages of what the page reads, and a second song (the English one) beside the first."""
import json
import re
from pathlib import Path

import pytest

from playground.pipeline import make_song

PUBLIC = Path(__file__).resolve().parents[2] / "public"
SONG_PATH = PUBLIC / "songs/umka-jazz/song.json"
FILES = [SONG_PATH, *(PUBLIC / f"lessons/{n}.json"
                      for n in json.loads((PUBLIC / "lessons/index.json").read_text(encoding="utf-8")))]


def pairs(node, path=""):
    """Every object with a text per language, and where it is. A lesson's `song` is a pair of ids, not of texts."""
    if isinstance(node, dict):
        if ("en" in node or "ru" in node) and not path.endswith(".song"):
            yield path, node
        for key, value in node.items():
            yield from pairs(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from pairs(value, f"{path}[{i}]")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_both_languages_are_there_and_english_has_english_quotes(path):
    for at, pair in pairs(json.loads(path.read_text(encoding="utf-8"))):
        assert set(pair) >= {"en", "ru"}, at
        assert bool(pair["en"].strip()) == bool(pair["ru"].strip()), at
        assert not re.search('[«»"]', pair["en"]), (at, pair["en"])


def test_the_exported_texts_are_those_of_the_step_files():
    """A texts-only export of what is committed changes nothing, and writes no audio."""
    recipe = make_song.load_recipe("umka-jazz")
    before = {p: p.read_bytes() for p in (SONG_PATH, recipe.work / "run.json")}
    audio = {p: p.stat().st_mtime_ns for p in SONG_PATH.parent.rglob("*.m4a")}
    make_song.refresh_texts(recipe)
    assert {p: p.read_bytes() for p in before} == before
    assert {p: p.stat().st_mtime_ns for p in audio} == audio


def test_the_song_says_what_language_it_is_sung_in():
    assert json.loads(SONG_PATH.read_text(encoding="utf-8"))["language"] == "ru"


def _recipe(tmp_path, **more):
    data = {"title": {"en": "T", "ru": "Т"}, "language": "en", "key": "Em", "style": "jazz_standard",
            "voice_config": "voice.json", "lead": "a.lead", "square": "b.lead", "open": "c.lead", "lyrics": "words.txt", "builds": "builds-of-the-run",
            "base": "en", "square_base": "en_square", "open_base": "en_open", "same_form_as": "umka-jazz"} | more
    work = tmp_path / "umka-jazz-en"
    work.mkdir(exist_ok=True)
    (work / "recipe.json").write_text(json.dumps(data), encoding="utf-8")


def test_a_second_song_is_described_by_its_own_recipe(tmp_path):
    _recipe(tmp_path)
    recipe = make_song.load_recipe("umka-jazz-en", works=tmp_path)
    assert recipe.id == "umka-jazz-en" and recipe.language == "en" and recipe.work == tmp_path / "umka-jazz-en"
    assert recipe.out == make_song.SONGS / "umka-jazz-en"
    assert recipe.lead == make_song.REPO / "a.lead"
    assert recipe.base == make_song.REPO / "builds-of-the-run/en"
    assert recipe.open == make_song.REPO / "c.lead" and recipe.open_base == make_song.REPO / "builds-of-the-run/en_open"
    assert recipe.same_form_as == "umka-jazz"


def test_a_song_without_a_recipe_or_with_half_of_one_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="recipe"):
        make_song.load_recipe("nowhere", works=tmp_path)
    _recipe(tmp_path, title={"en": "T"})
    with pytest.raises(SystemExit, match="title"):
        make_song.load_recipe("umka-jazz-en", works=tmp_path)


def test_the_second_song_must_keep_the_form_of_the_first():
    """The lessons' bar numbers serve both."""
    first = json.loads(SONG_PATH.read_text(encoding="utf-8"))
    make_song.check_same_form(first, json.loads(json.dumps(first)))
    for change in (lambda s: s["variants"].pop(), lambda s: s.update(bars=s["bars"] + 1),
                   lambda s: s["sections"][1].update(onset_q=12.0), lambda s: s.update(bpm=120),
                   lambda s: s["variants"][0]["chords"][3].update(symbol="C7")):
        other = json.loads(json.dumps(first))
        change(other)
        with pytest.raises(make_song.ExportError):
            make_song.check_same_form(first, other)


def test_the_published_english_song_keeps_the_form():
    path = PUBLIC / "songs/umka-jazz-en/song.json"
    if not path.is_file():
        pytest.skip("the English song is not exported yet")
    make_song.check_same_form(json.loads(SONG_PATH.read_text(encoding="utf-8")),
                              json.loads(path.read_text(encoding="utf-8")))
