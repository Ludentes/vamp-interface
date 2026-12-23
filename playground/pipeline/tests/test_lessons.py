"""The published lessons against the exported song (audio is git-ignored: `make_song` first)."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from playground.pipeline.export import MAX_STEM_BYTES, resolve

PUBLIC = Path(__file__).resolve().parents[2] / "public"
LESSONS = json.loads((PUBLIC / "lessons/index.json").read_text(encoding="utf-8"))
SONG_DIR = PUBLIC / "songs/umka-jazz"
SONG = json.loads((SONG_DIR / "song.json").read_text(encoding="utf-8"))


def lesson(name):
    return json.loads((PUBLIC / f"lessons/{name}.json").read_text(encoding="utf-8"))


def focus(data, variant_id):
    first, last = data["focus_bars"]
    variant = next(v for v in SONG["variants"] if v["id"] == variant_id)
    return variant, (first - 1) * 4, last * 4


def texts(node):
    if isinstance(node, dict):
        if set(node) >= {"en", "ru"}:
            yield node
        for value in node.values():
            yield from texts(value)
    elif isinstance(node, list):
        for value in node:
            yield from texts(value)


@pytest.mark.parametrize("name", LESSONS)
def test_every_claim_resolves(name):
    claims = [c for block in lesson(name)["explanation"] for c in block["claims"]]
    assert claims
    for claim in claims:
        assert resolve(SONG, claim["from"]) == claim["value"], claim["from"]


@pytest.mark.parametrize("name", LESSONS)
def test_texts_are_in_both_languages_without_numerals_or_a_false_promise(name):
    for text in texts(lesson(name)):
        assert text["en"].strip() and re.search("[а-яё]", text["ru"], re.I)
        both = text["en"] + text["ru"]
        assert not re.search(r"\b(V7|IV|ii|I)\b(?!')", text["ru"])
        assert not re.search(r"no dominant|without a dominant|нет доминант|без доминант|Ritz|Ритц", both, re.I)


def test_dominant_focus_has_a_pull_home_and_ends_on_home():
    data = lesson("dominant")
    variant, start, end = focus(data, "original")
    inside = [c for c in variant["chords"] if start <= c["onset_q"] < end]
    assert any(c["plain"]["en"] == "pull home" for c in inside) and inside[-1]["plain"]["en"] == "home"
    for other in data["variants"]:
        assert [c for c in focus(data, other)[0]["chords"] if start <= c["onset_q"] < end][-1]["plain"]["en"] == "home"


def test_syncopation_focus_has_moved_notes_in_its_first_bar():
    data = lesson("syncopation")
    a, start, end = focus(data, "original")
    b = focus(data, "square")[0]
    moved = [x["syllable"] for x, y in zip(a["melody"], b["melody"])
             if start <= x["onset_q"] < end and abs(x["onset_q"] - y["onset_q"]) > 0.1]
    assert len(moved) >= 3


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", "44100", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


@pytest.mark.parametrize("variant", SONG["variants"], ids=lambda v: v["id"])
def test_the_real_stems_do_not_clip_and_stay_small(variant):
    paths = {part: SONG_DIR / stem["file"] for part, stem in variant["stems"].items()}
    assert sum(p.stat().st_size for p in paths.values()) < MAX_STEM_BYTES
    band, voice = decode(paths["band"]), decode(paths["voice"])
    assert len(band) == len(voice)
    assert max(np.abs(band).max(), np.abs(voice).max(), np.abs(band + voice).max()) < 1.0


def test_the_band_onsets_sit_on_the_written_beats():
    """Voice alignment is measured by hand (consonants lead the note); the band's is checked here."""
    import librosa
    y = decode(SONG_DIR / "original_band.m4a").mean(axis=1)
    found = librosa.onset.onset_detect(y=y, sr=44100, hop_length=128, units="time")
    beats = np.arange(8, 128) * 60 / SONG["bpm"]
    errors = [found[np.argmin(np.abs(found - t))] - t for t in beats]
    assert abs(np.median([e for e in errors if abs(e) < 0.06])) < 0.02
