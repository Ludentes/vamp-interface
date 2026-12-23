"""The step texts a visitor reads on the song page: both languages, no internal history, true of the exported song."""
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from playground.pipeline import make_song

PUBLIC = Path(__file__).resolve().parents[2] / "public"
SONG = json.loads((PUBLIC / "songs/umka-jazz/song.json").read_text(encoding="utf-8"))
STEPS = {s["id"]: s for s in SONG["steps"]}
ORIGINAL = SONG["variants"][0]
CHORD = r"(?<![A-Za-z])[A-G][#b]?(?:m7b5|maj7|m7|m6|7)(?![A-Za-z0-9])"


def said(step, lang):
    parts = [step[k][lang] for k in ("title", "chosen", "why", "sound")]
    parts += [a[k][lang] for a in step["alternatives"] for k in ("what", "effect")]
    return "\n".join(parts)


@pytest.mark.parametrize("step", SONG["steps"], ids=lambda s: s["id"])
def test_a_step_is_written_for_a_visitor(step):
    for key in ("title", "chosen", "why"):
        assert step[key]["en"].strip() and re.search("[а-яё]", step[key]["ru"], re.I), key
        assert step[key]["en"] != step[key]["ru"]
    assert 1 <= len(step["alternatives"]) <= 2
    for alternative in step["alternatives"]:
        for lang in ("en", "ru"):
            assert alternative["what"][lang].strip() and alternative["effect"][lang].strip()
    both = said(step, "en") + said(step, "ru")
    history = r"this listener|earlier|previous version|rejected|critic|прошл|этот слушатель|слушатель отверг|критик|прежн"
    assert not re.search(history, both, re.I)
    assert not re.search(r"no dominant|нет доминант|без доминант|Ritz|Ритц", both, re.I)


def test_chords_are_named_as_the_score_names_them():
    used = {c["symbol"] for v in SONG["variants"] for c in v["chords"]}
    for step in SONG["steps"]:
        for lang in ("en", "ru"):
            assert set(re.findall(CHORD, said(step, lang))) <= used, step["id"]


def test_the_key_is_the_one_on_the_page():
    step = STEPS["key_and_chords"]
    last = ORIGINAL["chords"][-1]["symbol"]
    assert "E minor" in said(step, "en") and "G major" in said(step, "en") and last in said(step, "en")
    assert "ми минор" in said(step, "ru") and "соль мажор" in said(step, "ru") and last in said(step, "ru")
    for step in SONG["steps"]:
        assert not re.search(r"G minor|B flat|соль минор|си-бемоль", said(step, "en") + said(step, "ru"))


def test_the_numbers_in_the_checks_step_are_the_songs():
    step = STEPS["checks"]
    longest = max(n["dur_q"] for n in ORIGINAL["melody"]) * 60 / SONG["bpm"]
    assert round(longest, 1) == 0.7 and "0.7" in step["chosen"]["en"] and "0,7" in step["chosen"]["ru"]
    bars = [re.search(r"\d+", c["en"]).group() for c in ORIGINAL["checks"]]
    for lang, joiner in (("en", "and"), ("ru", "и")):
        assert f"{', '.join(bars[:-1])} {joiner} {bars[-1]}" in step["chosen"][lang]


def test_a_supplied_recording_is_remembered_and_must_exist(tmp_path):
    assert make_song.recording(None, tmp_path) is None
    take = tmp_path / "take.wav"
    take.write_bytes(b"RIFF")
    assert make_song.recording(str(take), tmp_path) == take
    assert make_song.recording(None, tmp_path) == take
    take.unlink()
    with pytest.raises(FileNotFoundError):
        make_song.recording(None, tmp_path)
    with pytest.raises(FileNotFoundError):
        make_song.recording(str(tmp_path / "missing.wav"), tmp_path)


def test_the_finished_recording_step_is_ready():
    from playground.pipeline.run_record import parse_step
    step = parse_step((make_song.WORK / "final/10_recording.md").read_text(encoding="utf-8"))
    assert step["title"] == {"en": "The finished recording", "ru": "Готовая запись"}
    assert step["why"]["ru"] and 1 <= len(step["alternatives"]) <= 2


def test_the_rhythm_step_says_where_the_shifted_syllables_really_land():
    """The first verse line: 0.6 after a beat, on one, just ahead of one, on one."""
    stressed = [n["onset_q"] % 1 for n in ORIGINAL["melody"] if n["stressed"]][:4]
    assert [round(x, 1) for x in stressed] == [0.6, 0.0, 0.6, 0.0]
    chosen = STEPS["rhythm_picture"]["chosen"]
    assert "чуть раньше следующего удара" in chosen["ru"] and "just ahead of a beat" in chosen["en"]


def test_the_checks_step_promises_nothing_the_page_does_not_show():
    chosen = STEPS["checks"]["chosen"]
    assert "by the score" not in chosen["en"] and "у нот" not in chosen["ru"]


def test_the_rubs_name_notes_in_the_readers_language():
    ru = [c["ru"] for v in SONG["variants"] for c in v["checks"]]
    assert ru and not any(re.search(r"нота [A-G]|царапает", t) for t in ru)


def test_the_song_page_names_the_versions_as_the_lessons_do():
    for name, at in (("dominant", 1), ("dominant", 2), ("syncopation", 1)):
        lesson = json.loads((PUBLIC / f"lessons/{name}.json").read_text(encoding="utf-8"))
        label = next(v for v in SONG["variants"] if v["id"] == lesson["variants"][at])["label"]
        assert label == lesson["labels"][at]


def test_a_checkout_without_the_sung_builds_says_so_and_stops(tmp_path, monkeypatch):
    real = make_song.load_recipe("umka-jazz")
    monkeypatch.setattr(make_song, "load_recipe", lambda _id: replace(real, base=tmp_path / "nowhere"))
    with pytest.raises(SystemExit, match="only on the computer where the song was made"):
        make_song.main([])
