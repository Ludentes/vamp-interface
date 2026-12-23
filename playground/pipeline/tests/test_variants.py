from pathlib import Path

import pytest

from playground.pipeline import make_song
from playground.pipeline.variants import (Arrival, VariantError, arrivals, check_same_except, lead_spec,
                                          with_dominant, with_open_endings)
from scripts.music_spec.compose import build, parse_lead

REPO = Path(__file__).resolve().parents[3]
DRAFTS = REPO / "data/song_spec/drafts/fundamentals"
JAZZ = (DRAFTS / "jazz_ru_a1.lead").read_text(encoding="utf-8")
MODAL = (DRAFTS / "modal_ru_a1.lead").read_text(encoding="utf-8")


def changed_chords(a, b):
    sa, sb = lead_spec(a), lead_spec(b)
    assert [c.time for c in sa.chords] == [c.time for c in sb.chords]
    return {x.time: (x.symbol, y.symbol) for x, y in zip(sa.chords, sb.chords) if x.symbol != y.symbol}


def test_arrivals_of_the_jazz_draft():
    found = arrivals(JAZZ)
    assert len(found) == 9
    assert all(isinstance(a, Arrival) for a in found)
    assert {(a.before, a.home, a.key) for a in found} == {("F7", "Bbmaj7", "Bb"), ("Bb7", "Ebmaj7", "Eb")}
    lines = JAZZ.splitlines()
    for a in found:   # line is 1-based, chord_index counts the chord symbols on that line
        symbols = lines[a.line - 1].split(":", 1)[1].replace("|", " ").split()
        assert symbols[a.chord_index] == a.before


def test_with_dominant_iv_changes_only_the_listed_chords_and_compiles():
    out = with_dominant(JAZZ, "IV")
    diff = changed_chords(JAZZ, out)
    assert sorted(diff) == [12.0, 28.0, 44.0, 60.0, 66.0, 82.0, 92.0, 108.0, 124.0]
    assert diff[12.0] == ("F7", "Ebmaj7")     # IV of Bb
    assert diff[66.0] == ("Bb7", "Abmaj7")    # the bridge uses its own key, Eb
    assert diff[124.0] == ("F7", "Ebmaj7")
    build(out)


def test_with_dominant_i_puts_home_already_there():
    diff = changed_chords(JAZZ, with_dominant(JAZZ, "I"))
    assert diff[12.0] == ("F7", "Bbmaj7") and diff[92.0] == ("Bb7", "Ebmaj7")
    assert len(diff) == 9


def test_iv_in_a_minor_key_is_m7():
    lead = ("meter: 4/4\nkey: Cm\nbpm: 100\nlyrics: data/song_spec/lyrics/umka_jazz.ru.txt\n% a\n"
            "chords: Cm7 | G7 | Cm7\n~:8 ~:8 ~:8\n")
    assert "chords: Cm7 | Fm7 | Cm7" in with_dominant(lead, "IV")


def test_repeated_section_is_edited_once_in_the_source():
    lead = ("meter: 4/4\nkey: C\nbpm: 100\nlyrics: data/song_spec/lyrics/umka_jazz.ru.txt\n% a\n"
            "chords: G7 | Cmaj7   # home\n~:8 ~:8\nrepeat: a\n")
    assert [(a.line, a.chord_index) for a in arrivals(lead)] == [(6, 0)]
    assert "chords: Fmaj7 | Cmaj7   # home\n" in with_dominant(lead, "IV")


def test_a_draft_with_no_dominant_is_refused():
    assert arrivals(MODAL) == []
    with pytest.raises(VariantError, match="no dominant"):
        with_dominant(MODAL, "IV")


def test_unknown_target_is_refused():
    with pytest.raises(VariantError):
        with_dominant(JAZZ, "ii")


def test_rhythm_accepts_a_moved_accent():
    out = JAZZ.replace("мы:C4:1 вхо:D4:5", "мы:C4:2 вхо:D4:4", 1)
    assert out != JAZZ
    check_same_except(JAZZ, out, "rhythm")


@pytest.mark.parametrize("old,new,what", [
    ("вхо:D4:5", "вхо:E4:5", "pitch"),
    ("вхо:D4:5", "вхи:D4:5", "syllable"),
    ("Bbmaj7 | G7", "Bbmaj7 | E7", "chord"),
    ("вхо:D4:5", "вхо:D4:13", "length"),
    ("key: Eb", "key: Ab", "key"),
])
def test_rhythm_refuses_other_changes(old, new, what):
    with pytest.raises(VariantError, match=what):
        check_same_except(JAZZ, JAZZ.replace(old, new, 1), "rhythm")


def test_chords_field_refuses_a_melody_change():
    check_same_except(JAZZ, with_dominant(JAZZ, "IV"), "chords")
    with pytest.raises(VariantError, match="note"):
        check_same_except(JAZZ, JAZZ.replace("мы:C4:1 вхо:D4:5", "мы:C4:2 вхо:D4:4", 1), "chords")
    assert parse_lead(JAZZ)


def sung(text):
    return [(length, pitch, syllable) for length, pitch, syllable, _ in parse_lead(text)[2]]


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
def test_open_endings_move_only_the_last_note_of_each_verse_one_step_up(song):
    text = make_song.load_recipe(song).lead.read_text(encoding="utf-8")
    out = with_open_endings(text)
    changed = [(a, b) for a, b in zip(sung(text), sung(out), strict=True) if a != b]
    assert len(changed) == 3
    for (la, pa, sa), (lb, pb, sb) in changed:
        assert (la, sa) == (lb, sb) and (pa, pb) == ("=G", "=A")          # in the draft's G minor
    assert [line for line in text.splitlines() if "chords:" in line] == [line for line in out.splitlines() if "chords:" in line]


def test_a_draft_whose_lines_never_end_on_home_is_refused():
    text = make_song.load_recipe("umka-jazz-en").lead.read_text(encoding="utf-8")
    with pytest.raises(VariantError, match="no line ends on the home note"):
        with_open_endings(with_open_endings(text))


def test_the_endings_field_refuses_any_other_note():
    text = make_song.load_recipe("umka-jazz-en").lead.read_text(encoding="utf-8")
    with pytest.raises(VariantError, match="note or rest 2 "):
        check_same_except(text, with_open_endings(text).replace("rise:Bb4", "rise:C5", 1), "endings")


def test_open_endings_read_a_line_the_way_the_composer_does():
    text = make_song.load_recipe("umka-jazz-en").lead.read_text(encoding="utf-8")
    noted = text.replace("go:G4:3 ~:3", "go:G4:3.0 ~:3 # was go:G4:3", 1)
    assert "go:A4:3.0 ~:3 # was go:G4:3" in with_open_endings(noted)
    with pytest.raises(VariantError, match="changes key inside"):
        with_open_endings(text.replace("rise:Bb4:2", "[K:G] rise:Bb4:2", 1))
