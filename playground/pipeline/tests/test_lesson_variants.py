import pytest

from playground.pipeline import lesson_variants as L
from playground.pipeline import make_song
from playground.pipeline.variants import VariantError, lead_spec, with_open_endings

SONGS = {i: make_song.load_recipe(i) for i in ("umka-jazz", "umka-jazz-en")}
LEADS = {i: r.lead.read_text(encoding="utf-8") for i, r in SONGS.items()}
SQUARES = {i: r.square.read_text(encoding="utf-8") for i, r in SONGS.items()}
both = pytest.mark.parametrize("song", SONGS)


def bridge(spec):
    """(start, end) of the middle part, in quarters."""
    starts = [t for t, _ in spec.sections] + [spec.end]
    i = [name for _, name in spec.sections].index("b")
    return starts[i], starts[i + 1]


def notes(text):
    return [(n.onset, n.dur, n.pitch) for n in lead_spec(text).notes]


@both
def test_major_moves_only_the_verses_and_keeps_the_middle(song):
    a, b = LEADS[song], L.with_major(LEADS[song])
    assert L.differences(a, b) == {"keys", "chords", "pitches"}
    sa, sb = lead_spec(a), lead_spec(b)
    lo, hi = bridge(sa)
    assert sb.key_at(0).name == "G" and sb.key_at(lo).name == sa.key_at(lo).name == "Bb"
    for x, y in zip(sa.notes, sb.notes):
        moved = y.pitch - x.pitch
        if lo <= x.onset < hi:
            assert moved == 0
        else:   # only the third and the sixth of the scale are different notes; both go up a semitone
            assert moved == (1 if x.pitch % 12 in (10, 3) else 0)
    # Nothing in the verses is outside G major.
    major = {7, 9, 11, 0, 2, 4, 6}
    for c in sb.chords:
        if not lo <= c.time < hi and c.time != hi - 2:
            assert set(c.pcs) <= major, c.symbol


@both
def test_phrase_ends_change_one_chord_each(song):
    a = LEADS[song]
    comma, surprise = L.with_half_close(a), L.with_surprise(a)
    assert L.differences(a, surprise) == {"chords"}
    assert L.differences(a, comma) == {"chords", "pitches"}
    assert notes(comma) == notes(with_open_endings(a))
    old = lead_spec(a).chords
    for text, new in ((comma, "D7"), (surprise, "Ebmaj7")):
        changed = [(x.time, x.symbol, y.symbol) for x, y in zip(old, lead_spec(text).chords) if x.symbol != y.symbol]
        assert changed == [(28.0, "Gm6", new), (60.0, "Gm6", new), (124.0, "Gm6", new)]


@both
def test_no_motif_keeps_rhythm_chords_and_words(song):
    a, b = LEADS[song], L.without_motif(LEADS[song])
    assert L.differences(a, b) == {"pitches"}
    lo, hi = bridge(lead_spec(a))

    def openings(text):   # the first four notes of each verse line
        spec = lead_spec(text)
        return [tuple(n.pitch for n in spec.notes if t < n.onset + 0.01 and n.onset < t + 3.5)
                for t in range(0, int(spec.end), 16) if not lo <= t < hi]
    assert len(set(openings(a))) == 1
    assert len(set(openings(b))) == len(openings(b)) == 6
    assert openings(a)[0] == openings(b)[0]
    assert [n for n in notes(a) if lo <= n[0] < hi] == [n for n in notes(b) if lo <= n[0] < hi]
    assert notes(a)[-1] == notes(b)[-1]                     # still ends at home
    assert min(p for _, _, p in notes(b)) >= 67             # E4 after the transposition: the lowest sung note allowed


@both
def test_same_middle_gives_the_middle_the_verse_chords_and_keeps_its_words(song):
    a, b = LEADS[song], L.with_same_middle(LEADS[song])
    assert L.differences(a, b) == {"keys", "chords", "pitches"}
    sa, sb = lead_spec(a), lead_spec(b)
    lo, hi = bridge(sa)
    verse = [(c.time, c.symbol) for c in sa.chords if c.time < lo / 2]
    assert [(c.time - lo, c.symbol) for c in sb.chords if lo <= c.time < hi] == verse
    assert sb.key_at(lo).name == sa.key_at(0).name
    assert [n for n in notes(a) if not lo <= n[0] < hi] == [n for n in notes(b) if not lo <= n[0] < hi]


@both
def test_wrong_stress_puts_the_weak_syllables_on_the_beats(song):
    a, b = SQUARES[song], L.with_wrong_stress(SQUARES[song])
    assert L.differences(a, b) == {"pitches", "rhythm"}
    lo, hi = bridge(lead_spec(a))
    for t in [t for t in range(0, 128, 16) if not lo <= t < hi]:
        first = [n for n in lead_spec(b).notes if t <= n.onset < t + 7.9]
        assert len(first) == 8
        assert all(n.onset % 1 == 0.5 and n.dur == 0.5 for n in first[0::2])      # the stressed ones: short, off the beat
        assert all(n.onset % 1 == 0 for n in first[1::2])
        assert all(w.pitch > s.pitch for s, w in zip(first[0::2], first[1::2]))   # the weak ones: higher
    assert sorted(p for _, _, p in notes(a)) == sorted(p for _, _, p in notes(b))


def test_no_blue_notes_moves_each_by_one_semitone():
    a = L.LESSON_BLUES["ru"].read_text(encoding="utf-8")
    b = L.without_blue_notes(a)
    assert L.differences(a, b) == {"pitches"}
    moved = {(x.pitch % 12, abs(x.pitch - y.pitch)) for x, y in zip(lead_spec(a).notes, lead_spec(b).notes)}
    assert {d for _, d in moved} == {0, 1} and {pc for pc, d in moved if d} == {7}
    scale = {4, 6, 8, 9, 11, 1, 3}   # E major
    assert {n.pitch % 12 for n in lead_spec(b).notes} <= scale


def test_the_blues_is_one_tune_in_two_languages():
    ru, en = (L.LESSON_BLUES[x].read_text(encoding="utf-8") for x in ("ru", "en"))
    assert notes(ru) == notes(en)
    assert [c.symbol for c in lead_spec(ru).chords] == [c.symbol for c in lead_spec(en).chords]


def test_an_unknown_chord_is_refused():
    with pytest.raises(VariantError, match="no major form"):
        L.with_major(LEADS["umka-jazz"].replace("Eb7 D7", "Ab7 D7", 1))


@pytest.mark.parametrize("change", [L.with_major, L.with_half_close, L.with_same_middle, L.without_motif])
def test_a_song_without_the_part_to_change_is_refused(change):
    lead = "meter: 4/4\nkey: C\nbpm: 100\nlyrics: data/song_spec/lyrics/umka_jazz.ru.txt\n% a\nchords: C | C\n~:8 ~:8\n"
    with pytest.raises(VariantError):
        change(lead)


def test_the_written_leads_are_what_the_builders_give():
    from playground.pipeline import lesson_leads
    for song in (*lesson_leads.JAZZ, *lesson_leads.BLUES):
        for version, text in lesson_leads.leads(song).items():
            assert lesson_leads.path(song, version).read_text(encoding="utf-8") == text, (song, version)
