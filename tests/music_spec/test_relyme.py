"""Tests for the ReLyMe port (scripts/music_spec/relyme_score.py): each rule must fire, or not, on small
hand-made drafts. spaCy is not needed: a fixed word -> POS tagger stands in for it.

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import relyme_score as R  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import parse_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402

POS = {"the": "DET", "a": "DET", "and": "CCONJ", "in": "ADP", "on": "ADP", "is": "AUX",
       "dog": "NOUN", "cat": "NOUN", "sun": "NOUN", "hill": "NOUN", "red": "ADJ", "в": "ADP", "такт": "NOUN",
       "и": "CCONJ", "код": "NOUN"}
STOP = {"the", "a", "and", "in", "on", "is", "и", "в"}


def fake_tagger(text):
    out = []
    for m in re.finditer(r"\w+|[^\w\s]", text):
        t = m.group(0)
        punct = not t[0].isalnum()
        out.append(R.Tok(m.start(), t, "PUNCT" if punct else POS.get(t, "VERB"), t in STOP, punct))
    return out


fake_tagger.name = "fake"


def song(lyrics: str, body: str, meter: str = "4/4", line_end: str = "section", lang: str = "en"):
    """lyrics: lyric-file lines (after 'lang' and '[verse]'); body: lead lines 'syl:pitch:eighths ...'."""
    text = f"lang: {lang}\n[verse]\n{lyrics}\n"
    bars_needed = 16
    abc, side = build(f"meter: {meter}\nkey: C\nbpm: 60\nlyrics: x.txt\n% verse\nchords: "
                      + " | ".join(["C"] * bars_needed) + "\n" + body + "\n")
    spec = attach_sidecar(from_abc(abc), side, parse_lyrics(text))
    return R.from_spec(spec, text, fake_tagger, line_end)


# ---------------------------------------------------------------- contour (score_en.py:11-48)

def test_period_needs_a_falling_end_comma_a_rising_one():
    # words: the(0) dog(1) ran. | the sun(4) rose, ...  the first word is never checked
    fall = song("the d+og r+an.", "the:G4:2 dog:E4:2 ran:C4:4 ~:8")
    assert R.contour(fall)[0] == 1.0
    rise = song("the d+og r+an.", "the:C4:2 dog:E4:2 ran:G4:4 ~:8")
    c, v = R.contour(rise)
    assert c == 0.0 and v[0]["want"] == "lower"
    comma = song("the d+og r+an,", "the:C4:2 dog:E4:2 ran:G4:4 ~:8")
    assert R.contour(comma)[0] == 1.0


def test_contour_restarts_at_the_note_after_each_mark():
    s = song("the d+og r+an, the c+at s+at.", "the:C4:1 dog:D4:1 ran:E4:2 the:A4:1 cat:G4:1 sat:F4:2 ~:8")
    assert R.contour(s)[0] == 1.0  # ',' E4 > C4; '.' F4 < A4 (the second sentence starts on A4)


def test_unpunctuated_line_ends_take_the_line_end_mode():
    lyr = "the d+og r+an\nthe c+at s+at"
    body = "the:C4:2 dog:E4:2 ran:G4:4\nthe:G4:2 cat:E4:2 sat:C4:4 ~:8"
    marks = lambda s: [w.mark for w in s.words if w.mark]  # noqa: E731
    assert marks(song(lyr, body)) == [",", "."]                # section end gets '.'
    assert marks(song(lyr, body, line_end="period")) == [".", "."]
    assert marks(song(lyr, body, line_end="none")) == []
    assert R.contour(song(lyr, body))[0] == 1.0


def test_exclamation_counts_as_period_and_quotes_dashes_are_ignored():
    _, words = R.lyric_words('lang: en\n[verse]\nthe d+og r+an!\n"the c+at", — s+at;\n')
    assert [R.sentence_mark(w, "none") for w in words] == ["", "", ".", "", ",", ","]


# ---------------------------------------------------------------- strong / weak positions (score_en.py:52-78)

def test_function_word_on_strong_beat_fires_on_weak_beat_does_not():
    on = song("the d+og r+an.", "the:C4:2 dog:E4:2 ran:G4:4 ~:8")      # the on beat 0
    aux, key, aux_v, _ = R.strong_weak(on)
    assert [v["syllable"] for v in aux_v] == ["the"] and aux == pytest.approx(2 / 3)
    off = song("the d+og r+an.", "~:2 the:C4:2 dog:E4:2 ran:G4:2 ~:8")  # the on beat 1
    assert R.strong_weak(off)[2] == []


def test_relyme_counts_the_whole_beat_as_strong_the_on_beat_variant_does_not():
    s = song("the d+og r+an.", "~:1 the:C4:1 dog:E4:4 ran:G4:2 ~:8")    # 'the' on the and-of-1
    assert len(R.strong_weak(s)[2]) == 1
    assert R.strong_weak(s, on_beat=True)[2] == []


def test_keyword_on_weak_beat_fires_every_syllable_unless_stress_aware():
    # keywords = the 3 most frequent non-stop NOUN/ADJ/PROPN tokens: dog (x2), red, sun
    s = song("the d+og, the d+og, r+ed s+un.", "~:2 the:C4:2 dog:E4:2 ~:2 the:C4:2 dog:E4:2 ~:2 red:G4:2 sun:C4:4 ~:8")
    assert s.keywords[0] == "dog" and set(s.keywords) == {"dog", "red", "sun"}
    _, key, _, key_v = R.strong_weak(s)
    # bar 1: rest, the(1), dog(2, strong), rest; bar 2: the(0), dog(1, weak), rest, red(3, weak); bar 3: sun(0)
    assert [v["syllable"] for v in key_v] == ["dog", "red"] and key == pytest.approx(1 - 2 / 6)
    two = song("r+ed h+ill-y.", "~:2 red:C4:2 hil:E4:2 ly:G4:2 ~:8")
    two.keywords = ["hilly"]
    for w in two.words:
        w.keyword = w.text == "hilly"
    # 'hil' on beat 2 (strong), 'ly' on beat 3 (weak): ReLyMe flags 'ly'; the stress-aware variant does not
    assert [v["syllable"] for v in R.strong_weak(two)[3]] == ["ly"]
    assert R.strong_weak(two, stress_aware=True)[3] == []


def test_three_four_has_one_strong_beat():
    s = song("the d+og r+an.", "the:C4:2 dog:E4:2 ran:G4:2 ~:6", meter="3/4")
    assert [x.strong for x in s.syls] == [True, False, False]  # ReLyMe's 4/4 grid would call beat 2 strong


# ---------------------------------------------------------------- pauses (score_en.py:81-124)

def test_mark_without_a_rest_is_a_missed_rest_and_the_last_word_is_always_credited():
    s = song("the d+og r+an, the c+at s+at.", "the:C4:1 dog:D4:1 ran:E4:2 the:A4:1 cat:G4:1 sat:F4:2")
    mr, _, mr_v, _ = R.pauses(s)
    assert [v["word"] for v in mr_v] == ["ran"] and mr == 0.5
    rest = song("the d+og r+an, the c+at s+at.", "the:C4:1 dog:D4:1 ran:E4:1 ~:1 the:A4:1 cat:G4:1 sat:F4:2")
    assert R.pauses(rest)[0] == 1.0


def test_long_note_variant_credits_a_held_line_end():
    s = song("the d+og r+an, the c+at s+at.", "the:C4:1 dog:D4:1 ran:E4:2 the:A4:1 cat:G4:1 sat:F4:2")
    assert R.pauses(s, long_note_counts=True)[0] == 1.0  # 'ran' lasts a full beat


def test_rest_inside_a_word_breaks_the_phrase_short_gap_does_not():
    broken = song("the h+ill-y r+ed.", "the:C4:2 hil:E4:2 ~:2 ly:G4:2 red:C4:4 ~:4")
    _, bp, _, bp_v = R.pauses(broken)
    assert bp == 0.0 and bp_v[0]["syllable"] == "ly" and bp_v[0]["gap_beats"] == 1.0
    short = song("the h+ill-y r+ed.", "the:C4:2 hil:E4:1.5 ~:0.5 ly:G4:2 red:C4:4 ~:4")  # a sixteenth gap
    assert R.pauses(short)[1] == 1.0
    between = song("the h+ill-y r+ed.", "the:C4:2 hil:E4:2 ly:G4:2 ~:4 red:C4:4")      # rest between words
    assert R.pauses(between)[1] == 1.0


# ---------------------------------------------------------------- structure (midi_adjust.py, pd_dd.py, md.py)

def test_split_pairs_follows_the_strct_split():
    assert R.split_pairs([1, 2, 3, 1, 2, 3]) == [(0, 3), (1, 4), (2, 5)]   # testmid/en/tele-en.strct
    assert R.split_pairs([0, 1, 0, 2]) == [(0, 2)]
    assert R.split_pairs([0, 1, 2]) == []


def test_identical_parallel_lines_score_perfect_structure_none_without_repeats():
    same = song("the d+og r+an\nthe c+at s+at",
                "the:C4:1 dog:E4:1 ran:G4:2 ~:4\nthe:C4:1 cat:E4:1 sat:G4:2 ~:4")
    st = R.structure(same)
    assert st["pd"] == pytest.approx(1.0) and st["dd"] == pytest.approx(1.0) and st["md"] == pytest.approx(0.0)
    moved = song("the d+og r+an\nthe c+at s+at",
                 "the:C4:1 dog:E4:1 ran:G4:2 ~:4\nthe:C5:1 cat:B4:1 sat:A4:2 ~:4")
    st2 = R.structure(moved)
    assert st2["md"] > 0 and st2["pd"] == 0.0
    lone = song("the d+og r+an\nr+ed h+ill-y and the s+un", "the:C4:1 dog:E4:1 ran:G4:2 ~:4\n"
                "red:C4:1 hil:E4:1 ly:G4:1 and:A4:1 the:G4:1 sun:E4:3 ~:8")
    assert R.structure(lone) is None


def test_dtw_cost_is_total_path_cost():
    assert R.dtw_cost([0, 1, 2], [0, 1, 2]) == 0
    assert R.dtw_cost([0, 0, 1], [0, 1]) == 0          # warping absorbs the repeat
    assert R.dtw_cost([0, 1], [0, 3]) == 2


def test_vocab_floors_to_sixteenths_like_relyme():
    assert R._vocab(120) == 0.25 and R._vocab(50) == 0.25 and R._vocab(479) == 0.75 and R._vocab(-5) == 33.0


# ---------------------------------------------------------------- language plumbing

def test_russian_proclitic_takes_the_tag_of_its_content_word():
    s = song("К+од и в т+акт.", "код:C4:2 и:D4:2 втакт:E4:4 ~:8", lang="ru")
    w = {x.text: x for x in s.words}
    assert w["втакт"].pos == "NOUN" and not w["втакт"].aux and w["и"].aux


@pytest.mark.parametrize("name", ["silent_night.en", "umka.en", "umka.ru"])
def test_punctuation_pass_finds_the_same_words_as_lyrics_py(name):
    text = (REPO / "data/song_spec/lyrics" / f"{name}.txt").read_text(encoding="utf-8")
    lyr = parse_lyrics(text)
    _, words = R.lyric_words(text)
    assert len(words) == lyr.syllables[-1].word + 1
    assert [w.line for w in words] == [lyr.syllables[next(i for i, s in enumerate(lyr.syllables) if s.word == k)].line
                                       for k in range(len(words))]


def test_score_song_reports_per_line_violations_and_weights():
    s = song("the d+og r+an, the c+at s+at.", "the:C4:1 dog:D4:1 ran:E4:2 the:A4:1 cat:G4:1 sat:F4:2")
    r = R.score_song(s)
    sc = r["scores"]
    assert sc["rhythm"] == pytest.approx(0.3 * sc["sw"] + 0.7 * sc["ps"])
    assert r["overall_no_struct"] == pytest.approx((0.5 * sc["contour"] + 0.2 * sc["rhythm"]) / 0.7)
    assert "no_rest_at_mark" in r["violations"]["0"] and "aux_on_strong" in r["violations"]["0"]
