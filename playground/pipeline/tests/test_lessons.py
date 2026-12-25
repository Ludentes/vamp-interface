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


def songs_of(name):
    """The lesson's own song in each language."""
    return {lang: json.loads((PUBLIC / f"songs/{song}/song.json").read_text(encoding="utf-8"))
            for lang, song in lesson(name)["song"].items()}


def versions(name, lang="ru"):
    song = songs_of(name)[lang]
    return [next(v for v in song["variants"] if v["id"] == i) for i in lesson(name)["variants"]]


def bar(event):
    return int((event["onset_q"] + 0.05) // 4) + 1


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


@pytest.mark.parametrize("lang", ["en", "ru"])
@pytest.mark.parametrize("name", LESSONS)
def test_every_claim_resolves_in_both_songs(name, lang):
    blocks, song = lesson(name)["explanation"], songs_of(name)[lang]
    assert all(block["claims"] for block in blocks)
    for claim in (c for block in blocks for c in block["claims"]):
        assert resolve(song, claim["from"]) == claim["value"], claim["from"]


@pytest.mark.parametrize("lang", ["en", "ru"])
@pytest.mark.parametrize("name", LESSONS)
def test_the_claims_speak_of_the_versions_the_lesson_plays(name, lang):
    """`variants[n]` counts in the song, not in the lesson: an easy slip. The original may be quoted anywhere."""
    ids = [v["id"] for v in songs_of(name)[lang]["variants"]]
    used = {ids[int(n)] for block in lesson(name)["explanation"] for c in block["claims"]
            for n in re.findall(r"^variants\[(\d+)\]", c["from"])}
    assert used <= {*lesson(name)["variants"], "original"}


@pytest.mark.parametrize("name", LESSONS)
def test_every_lesson_has_all_its_parts(name):
    data = lesson(name)
    assert len(data["labels"]) == len(data["variants"]) and len(data["choices"]) >= 3
    assert all(c["reply"]["en"] and c["reply"]["ru"] for c in data["choices"])
    first, last = data["focus_bars"]
    assert 4 <= last - first + 1 <= 8 and data["term"] and data["check_answer"]


@pytest.mark.parametrize("name", LESSONS)
def test_texts_are_in_both_languages_without_numerals_or_a_false_promise(name):
    data = lesson(name)
    ids = data.pop("song")                                                            # ids, not texts
    assert ids["en"] == ids["ru"] + "-en"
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
        if variant["id"] == "major":            # its verses pull to G#m7, which the legend explains as colour
            continue
        named = {(int(c["onset_q"] // 4) + 1, c["symbol"]): c["plain"]["en"] for c in variant["chords"]}
        assert "colour" not in named.values()
        if variant["id"] != "same-middle":      # there the middle ends like a verse
            assert named[26, "F#m7b5"] == "away"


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
    if name != "motif":                                  # a term is used where it is explained, not before
        assert not re.search("мотив", said, re.I)
    banned = (r"как прибытие|приплыва|вслушай|лихост|лише |уворачив|пританцов|выскакив|поступает наоборот|"
              r"набор нот|семейств|дом наступ|прибыти|главный аккорд|барабан|роял|set of notes|"
              r"слышат такой конец|без толчка|swagger|Many people hear")
    assert not re.search(banned, said, re.I)


def changed(a, b, key="pitch"):
    return [(x, y) for x, y in zip(a["melody"], b["melody"], strict=True) if x[key] != y[key]]


def words_of(variant):
    return [n["syllable"] for n in variant["melody"]]


def said_in(text, *numbers):
    return all(str(n) in t for t in text.values() for n in numbers)


BOTH = pytest.mark.parametrize("lang", ["en", "ru"])


@BOTH
@pytest.mark.parametrize("name", [n for n in LESSONS if n not in ("home", "dominant", "syncopation")])
def test_the_versions_of_a_lesson_sing_the_same_words(name, lang):
    first, *others = versions(name, lang)
    assert all(words_of(v) == words_of(first) for v in others)


@BOTH
def test_major_lifts_the_third_and_the_sixth_and_leaves_home_and_the_middle(lang):
    a, b = versions("major-minor", lang)
    moved = changed(a, b)
    assert {(x["pitch"] % 12, y["pitch"] - x["pitch"]) for x, y in moved} == {(7, 1), (0, 1)}
    assert not [x for x, _ in moved if 19 <= bar(x) <= 26]
    assert not [x for x, _ in zip(a["melody"], b["melody"]) if not 19 <= bar(x) <= 26 and x["pitch"] % 12 in (7, 0)
                and x not in [m for m, _ in moved]]                                      # "every G", "every C"
    chords = [[(c["onset_q"], c["symbol"]) for c in v["chords"] if 19 <= bar(c) <= 26] for v in (a, b)]
    assert chords[0] == chords[1] and said_in(lesson("major-minor")["check_answer"], 19, 26)
    assert said_in(lesson("major-minor")["explanation"][0]["text"], len(moved), len(a["melody"]))


@BOTH
def test_the_three_phrase_ends_differ_only_in_the_closing_bars(lang):
    a, half, surprise = versions("phrase-ends", lang)
    closing = {10, 18, 34}
    for other, symbol, pitch in ((half, "B7", 66), (surprise, "Cmaj7", 64)):
        differ = [(x, y) for x, y in zip(a["chords"], other["chords"], strict=True) if x["symbol"] != y["symbol"]]
        assert {bar(y) for _, y in differ} - {2} == closing and {y["symbol"] for _, y in differ} == {symbol}
        last = [[n for n in other["melody"] if bar(n) == b][-1]["pitch"] for b in sorted(closing)]
        assert last == [pitch] * 3 and {bar(x) for x, _ in changed(a, other)} <= closing
    assert [c["symbol"] for c in a["chords"] if bar(c) == 26][-1] == "B7"                # the check's comma


@BOTH
def test_only_the_key_note_chord_is_called_home(lang):
    """The surprise ending would otherwise be labelled "home", which the lesson denies."""
    for variant in songs_of("phrase-ends")[lang]["variants"]:
        named = {c["symbol"][:2].rstrip("m67") for c in variant["chords"] if c["plain"]["en"] == "home"}
        assert named <= {"E", "G"}, variant["id"]
    ends = [[c["plain"]["en"] for c in v["chords"] if bar(c) == 10][-1] for v in versions("phrase-ends", lang)]
    assert ends[0] == "home" and "home" not in ends[1:]


@BOTH
def test_swing_moves_only_the_notes_between_the_beats(lang):
    b, a = versions("swing", lang)                        # here the song as written is version B
    assert not changed(a, b) and [c["symbol"] for c in a["chords"]] == [c["symbol"] for c in b["chords"]]
    late = 0.0440                                                                       # the voice's own delay with swing
    for x, y in zip(a["melody"], b["melody"]):
        assert y["onset_q"] * 2 % 1 == 0
        assert abs(x["onset_q"] - y["onset_q"] - late - (0.0895 if y["onset_q"] % 1 else 0)) < 0.002
    assert abs(late * 60 / 132 - 0.02) < 0.001 and 0.55 < 0.5895 < 0.65                   # the figures in the text


@BOTH
def test_the_figure_opens_six_lines_of_the_verses_and_never_returns_without_the_motif(lang):
    b, a = versions("motif", lang)                        # here the song as written is version B
    def figure_bars(v):
        found = []
        for i, note in enumerate(v["melody"]):
            four = v["melody"][i:i + 4]
            if [n["pitch"] for n in four] == [67, 64, 71, 67] and abs(note["onset_q"] % 4 - 0.6335) < 0.01:
                found.append(bar(note))
        return found
    assert figure_bars(a) == [3, 7, 11, 15, 27, 31] and figure_bars(b) == [3]
    assert said_in(lesson("motif")["check_answer"], *figure_bars(a))
    moved = changed(a, b)
    assert not changed(a, b, "onset_q") and {bar(x) for x, _ in moved}.isdisjoint({3, 4, 5, 6, *range(19, 27)})
    assert said_in(lesson("motif")["explanation"][0]["text"], len(moved), len(a["melody"]))


@BOTH
def test_only_the_middle_part_differs_in_the_form_lesson(lang):
    b, a = versions("form", lang)                        # here the song as written is version B
    assert {bar(x) for x, _ in changed(a, b)} <= set(range(19, 27)) and not changed(a, b, "onset_q")
    outside = [[(c["onset_q"], c["symbol"]) for c in v["chords"] if not 19 <= bar(c) <= 26] for v in (a, b)]
    assert outside[0] == outside[1]
    top = max(n["pitch"] for n in a["melody"])
    assert top == 76 and {bar(n) for n in a["melody"] if n["pitch"] == top} <= set(range(19, 27))
    assert max(n["pitch"] for n in b["melody"]) < top


@BOTH
def test_wrong_stress_turns_the_pairs_only_in_the_first_half_of_each_verse_line(lang):
    a, b = versions("words-tune", lang)
    assert a["stems"]["band"] == b["stems"]["band"]
    assert {bar(x) for x, _ in changed(a, b)} == {i + d for i in (3, 7, 11, 15, 27, 31) for d in (0, 1)}
    line = range(3, 11)
    on_beat = [sum(n["stressed"] and n["onset_q"] % 1 < 0.1 for n in v["melody"] if bar(n) in line) for v in (a, b)]
    assert on_beat[0] > on_beat[1]


@BOTH
def test_blue_notes_are_all_g_and_become_notes_of_e_major(lang):
    a, b = versions("blue-notes", lang)
    moved, major = changed(a, b), {4, 6, 8, 9, 11, 1, 3}
    assert {x["pitch"] % 12 for x, _ in moved} == {7} and {n["pitch"] % 12 for n in b["melody"]} <= major
    up = sum(y["pitch"] > x["pitch"] for x, y in moved)
    assert (len(moved), up, len(a["melody"])) == (23, 7, 84) and a["stems"]["band"] == b["stems"]["band"]
    assert all(abs(x["pitch"] - y["pitch"]) == 1 for x, y in moved)


@BOTH
def test_the_genres_share_every_note_and_have_only_recordings(lang):
    first, *others = versions("genre", lang)
    assert all(v["melody"] == first["melody"] for v in others)
    assert all(set(v["stems"]) == {"band"} for v in [first, *others])


def test_the_dominant_lessons_tab_title_keeps_the_answer_back():
    assert lesson("dominant")["title"] == {"en": "The chord before the end", "ru": "Аккорд перед концом"}


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", "44100", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def played():
    """Every version of every song a lesson uses."""
    for song in sorted({s for n in LESSONS for s in lesson(n)["song"].values()}):
        for v in json.loads((PUBLIC / f"songs/{song}/song.json").read_text(encoding="utf-8"))["variants"]:
            yield pytest.param(song, v, id=f"{song}:{v['id']}")


@pytest.mark.parametrize("song, variant", list(played()))
def test_the_real_stems_do_not_clip_and_stay_small(song, variant):
    paths = {part: PUBLIC / "songs" / song / stem["file"] for part, stem in variant["stems"].items()}
    assert sum(p.stat().st_size for p in paths.values()) < MAX_STEM_BYTES
    parts = [decode(p) for p in paths.values()]
    assert len({len(p) for p in parts}) == 1
    assert max(np.abs(sum(parts)).max(), *(np.abs(p).max() for p in parts)) < 1.0


def test_the_band_onsets_sit_on_the_written_beats():
    """Voice alignment is measured by hand (consonants lead the note); the band's is checked here."""
    import librosa
    y = decode(SONG_DIR / "original_band.m4a").mean(axis=1)
    found = librosa.onset.onset_detect(y=y, sr=44100, hop_length=128, units="time")
    beats = np.arange(8, 128) * 60 / SONG["bpm"]
    errors = [found[np.argmin(np.abs(found - t))] - t for t in beats]
    assert abs(np.median([e for e in errors if abs(e) < 0.06])) < 0.02


@pytest.mark.parametrize("name", LESSONS)
def test_the_check_does_not_name_a_version_its_button_does_not_play(name):
    """The button under the check starts the first version, A: "play the whole song in B" would play the wrong one."""
    check = lesson(name).get("check", {"en": "", "ru": ""})
    assert not re.search(r"song in [BC]\b", check["en"]) and not re.search(r"песню в варианте [BC]\b", check["ru"])


@pytest.mark.parametrize("name, plain", [("swing", "In A the two are equal"), ("motif", "In B every line of the verses starts with the same"),
                                         ("form", "In B it moves from E minor to G major")])
def test_the_letters_in_the_text_follow_the_order_of_the_versions(name, plain):
    assert lesson(name)["variants"][1] == "original" and any(plain in e["text"]["en"] for e in lesson(name)["explanation"])
