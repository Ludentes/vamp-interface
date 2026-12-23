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
    data = lesson(name)
    assert data.pop("song") == {"en": "umka-jazz-en", "ru": "umka-jazz"}              # ids, not texts
    for text in texts(data):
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


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
def test_the_home_lesson_changes_only_the_last_note_of_each_verse(song):
    data = json.loads((PUBLIC / f"songs/{song}/song.json").read_text(encoding="utf-8"))
    a, b = (next(v for v in data["variants"] if v["id"] == i) for i in lesson("home")["variants"])
    moved = [(x, y) for x, y in zip(a["melody"], b["melody"], strict=True) if x != y]
    assert [int(x["onset_q"] // 4) + 1 for x, _ in moved] == [10, 18, 34]
    assert all(x | {"pitch": y["pitch"]} == y and (x["pitch"], y["pitch"]) == (64, 66) for x, y in moved)
    assert a["chords"] == b["chords"] and a["stems"]["band"] == b["stems"]["band"]
    ends = [n["pitch"] for n in a["melody"]]
    assert (sum(p % 12 == 4 for p in ends), len(ends)) == (14, 122) and all("14" in t and "122" in t for t in
                                                             lesson("home")["explanation"][3]["text"].values())


def shifted(first_bar, last_bar):
    """The stressed syllables of those bars that start elsewhere in `square`."""
    a, b = (next(v for v in SONG["variants"] if v["id"] == i) for i in ("original", "square"))
    return [x["syllable"] for x, y in zip(a["melody"], b["melody"]) if x["stressed"]
            and (first_bar - 1) * 4 <= x["onset_q"] < last_bar * 4 and abs(x["onset_q"] - y["onset_q"]) > 0.1]


def test_syncopation_loops_a_lead_in_and_four_moved_stresses_without_chords():
    data = lesson("syncopation")
    assert data["focus_bars"] == [1, 8] and len(shifted(1, 8)) == 4 and data["hide_chords"] is True
    first = next(n for n in SONG["variants"][0]["melody"] if n["syllable"] == "брось")
    assert 0.5 < first["onset_q"] % 1 < 0.75            # more than half-way to the next tap, as the text says


def test_the_middle_section_the_last_step_asks_about_has_no_shifted_stress():
    assert "19" in lesson("syncopation")["check"]["en"] and shifted(19, 26) == []


def test_after_the_intro_home_is_reached_by_a_pull_eight_times():
    chords = SONG["variants"][0]["chords"]
    arrivals = [b["onset_q"] for a, b in zip(chords, chords[1:])
                if a["plain"]["en"] == "pull home" and b["plain"]["en"] == "home" and b["onset_q"] >= 8]
    check = lesson("dominant")["check"]
    assert len(arrivals) == 8 and "eight" in check["en"].lower() and "восемь" in check["ru"].lower()
    answer = lesson("dominant")["check_answer"]
    named = [int(n) for n in re.findall(r"\d+", answer["ru"].split(".")[0])]
    assert named == [int(t // 4) + 1 for t in arrivals]


def test_the_places_that_sound_like_arrivals_but_are_not_counted_are_explained():
    """D7 to Gmaj7 outside the middle pull, and the last chord is reached from the subdominant."""
    chords = SONG["variants"][0]["chords"]
    stops = [int(b["onset_q"] // 4) + 1 for a, b in zip(chords, chords[1:])
             if a["symbol"] == "D7" and b["symbol"] == "Gmaj7" and b["plain"]["en"] == "stop"]
    last = int(chords[-1]["onset_q"] // 4) + 1
    answer = lesson("dominant")["check_answer"]
    assert stops == [6, 14, 30] and last == 36 and chords[-2]["function"] == "S"
    assert "6, 14 и 30" in answer["ru"] and "6, 14 and 30" in answer["en"] and "36" in answer["ru"] + answer["en"]


def test_every_chord_before_a_pull_home_has_a_plain_name_and_none_is_left_as_colour():
    for variant in SONG["variants"]:
        named = {(int(c["onset_q"] // 4) + 1, c["symbol"]): c["plain"]["en"] for c in variant["chords"]}
        assert named[26, "F#m7b5"] == "away" and "colour" not in named.values()


def test_no_russian_sentence_starts_with_a_bare_version_letter():
    """«В B» reads as «В В» on screen."""
    for name in LESSONS:
        for text in texts(lesson(name)):
            assert not re.search(r"(^|[.!?:] )В [ABC]\b", text["ru"]), text["ru"]


@pytest.mark.parametrize("name", LESSONS)
def test_the_texts_keep_to_plain_words_and_mark_nobody(name):
    data = lesson(name)
    assert data["check"]["en"] and data["check"]["ru"]
    said = " ".join(t["ru"] + " " + t["en"] for t in texts(data))
    banned = (r"мотив|как прибытие|приплыва|вслушай|лихост|лише |уворачив|пританцов|выскакив|поступает наоборот|"
              r"набор нот|семейств|дом наступ|прибыти|главный аккорд|барабан|роял|set of notes|"
              r"слышат такой конец|без толчка|swagger|Many people hear")
    assert not re.search(banned, said, re.I)


def test_the_dominant_lessons_tab_title_keeps_the_answer_back():
    assert lesson("dominant")["title"] == {"en": "The chord before the end", "ru": "Аккорд перед концом"}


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
