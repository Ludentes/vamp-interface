"""The step texts a visitor reads on the song page: both languages, no internal history, true of the exported song."""
import json
import re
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
