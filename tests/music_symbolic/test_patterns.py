"""The performance layer's pattern engine (composer-fundamentals design, *Performance layer slice*, *Patterns*; plan
Tasks 36-39): each pattern's rules as numbers on a 12-bar blues, a ii-V-I chain and a Dorian vamp, built as Songs
from small lead sheets (CPU only, no audio).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_patterns.py -q
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose  # noqa: E402
from scripts.music_spec.harmony import name_pc  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_symbolic import patterns  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

# One sung line per four bars of 4/4: two bars of rest, then 2 + 2 + 4 + 8 eighths sung (32 eighths a line). The
# rest first: the draft has its own two-bar intro (build_song adds none) and the song gets the two-bar outro.
LINE = "~:16 {w0}:{p0}:2 {w1}:{p1}:2 {w2}:{p2}:4 {w3}:{p3}:8"
WORDS = [("the", "sun", "is", "low"), ("the", "day", "is", "long"), ("the", "road", "is", "home"),
         ("the", "moon", "is", "high")]

FIXTURES = {
    # a 12-bar blues in F (the slow change), shuffle
    "blues": dict(key="F", style="blues", bpm=80,
                  chords="F7 | Bb7 | F7 | F7 | Bb7 | Bb7 | F7 | F7 | C7 | Bb7 | F7 | C7",
                  pitches=[("C4", "Eb4", "F4", "C4"), ("C4", "Eb4", "F4", "D4"), ("C4", "Eb4", "F4", "C4")]),
    # a ii-V-I chain in C with written tensions, swing
    "two_five": dict(key="C", style="jazz_standard", bpm=120,
                     chords="Dm9 G7b9 | Cmaj7 | Em7 A7b9 | Dm7 G13 | Cmaj9 | F7#11 | Dm7 G7 | C6",
                     pitches=[("F4", "F4", "E4", "E4"), ("G4", "G4", "D4", "D4")]),
    # a Dorian vamp, straight, with the mediant colour chord
    "dorian": dict(key="D dorian", style="modal_soul_jazz", bpm=96,
                   chords="Dm7 | Dm7 | G7 | Dm7 | Dm7 | Dm7 | Bb7 | Dm7",
                   pitches=[("D4", "F4", "A4", "E4"), ("D4", "F4", "D4", "D4")]),
}


def lead(tmp_path, name, key, style, bpm, chords, pitches, meter="4/4", riff=None):
    lines = [LINE.format(**{f"w{i}": w[i] for i in range(4)}, **{f"p{i}": p[i] for i in range(4)})
             for w, p in zip(WORDS, pitches)]
    lyr = tmp_path / f"{name}.en.txt"
    lyr.write_text("lang: en\n[verse]\n" + "\n".join(" ".join(WORDS[i]) for i in range(len(pitches))) + "\n",
                   encoding="utf-8")
    head = f"meter: {meter}\nkey: {key}\nbpm: {bpm}\nlyrics: {lyr}\nstyle: {style}\n" + (f"riff: {riff}\n" if riff else "")
    text = f"{head}% verse\nchords: {chords}\n" + "\n".join(lines) + "\n"
    (tmp_path / f"{name}.lead").write_text(text, encoding="utf-8")
    abc, side = compose.build(text)
    (tmp_path / f"{name}.abc").write_text(abc, encoding="utf-8")
    (tmp_path / f"{name}.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / f"{name}.abc")


@pytest.fixture(scope="module")
def songs(tmp_path_factory):
    d = tmp_path_factory.mktemp("patterns")
    return {k: build_song(lead(d, k, **v)) for k, v in FIXTURES.items()}


def _walk(song):
    return patterns.play(song, "jazz_swing", "bass", patterns.walking_bass)


# ---------------------------------------------------------------- Task 36: engine and walking bass
@pytest.mark.parametrize("name", list(FIXTURES))
def test_walking_bass_rules_hold(songs, name):
    song = songs[name]
    notes = _walk(song)
    rules = patterns.walking_rules(song, notes)
    assert rules["bass_on_beat1_share"] >= 0.90, rules
    assert rules["beat4_approach_share"] >= 0.80, rules
    assert rules["bass_out_of_range"] == 0, rules
    assert all(28 <= n.pitch <= 48 for n in notes)


@pytest.mark.parametrize("name", list(FIXTURES))
def test_walking_bass_is_quarters_with_the_chord_bass_on_one(songs, name):
    song = songs[name]
    notes = [n for n in _walk(song) if n.role == "walk"]
    assert notes and all(abs(n.dur - 1.0) < 1e-9 for n in notes)
    readings = patterns.readings_by_time(song)
    for b0, _, _ in song.spec.bars[:-1]:
        one = [n for n in notes if abs(n.onset - b0) < 1e-9]
        assert len(one) == 1 and one[0].pitch % 12 == name_pc(readings(b0).bass)


def test_walking_bass_beat_four_leads_to_the_next_bass(songs):
    notes = sorted(_walk(songs["two_five"]), key=lambda n: n.onset)
    for a, b in zip(notes, notes[1:]):
        if b.role == "walk" and abs(b.onset - a.onset - 1) < 1e-9 and abs((b.onset % 4)) < 1e-9:
            assert abs(b.pitch - a.pitch) <= 2


def test_texture_refuses_a_meter_it_does_not_support(tmp_path):
    song_6_8 = build_song(lead(tmp_path, "six", key="C", style="jazz_standard", bpm=100, meter="6/8",
                               chords="C | G7 | C | C | G7 | C | G7 | C | C | G7 | C | C",
                               pitches=[("E4", "G4", "E4", "C4"), ("E4", "G4", "D4", "C4")]))
    with pytest.raises(ValueError, match=r"(?s)(?=.*6/8)(?=.*jazz_swing)"):
        patterns.render(song_6_8, "jazz_swing")
    with pytest.raises(ValueError, match="unknown texture"):
        patterns.render(song_6_8, "tango")


def test_drum_hit_unpacks_as_a_triple():
    q, kind, vel = patterns.DrumHit(1.0, "snare", 30)
    assert (q, kind, vel) == (1.0, "snare", 30)
    assert tuple(patterns.DrumHit(0.0, "kick")) == (0.0, "kick", 100)


# ---------------------------------------------------------------- Task 37: boogie bass and riff/ostinato parts
def _root(r):
    return name_pc(r.root)


def test_boogie_bass_plays_root_fifth_sixth_flat_seventh(songs):
    song = songs["blues"]
    notes = patterns.play(song, "blues_shuffle", "bass", patterns.boogie_bass)
    at = patterns.readings_by_time(song)
    body = [n for n in notes if n.role == "boogie"]
    assert body and all(abs(n.dur - 0.5) < 1e-9 for n in body)
    for b0, blen, _ in song.spec.bars[:-1]:
        bar = [n for n in body if b0 - 1e-9 <= n.onset < b0 + blen - 1e-9]
        r = at(b0)
        assert {(n.pitch - _root(r)) % 12 for n in bar} == {0, 7, 9, 10}, (b0, r.symbol)
    rules = patterns.check_rules(song, notes, [], "blues_shuffle")
    assert rules["boogie_pattern_share"] == 1.0 and patterns.rules_broken(rules) == []


def test_parse_riff():
    assert patterns.parse_riff("1 b3 4 5 | b7 5 4 b3") == [[(1, 0), (3, -1), (4, 0), (5, 0)],
                                                            [(7, -1), (5, 0), (4, 0), (3, -1)]]
    assert patterns.parse_riff("1 - #4 8") == [[(1, 0), None, (4, 1), (8, 0)]]
    for bad in ("", "1 x", "0 1", "1 2 3 4 5 6 7 8 9", "- -", "1 9"):
        with pytest.raises(ValueError, match="riff"):
            patterns.parse_riff(bad)


def _riff_bars(notes, song):
    out = {}
    for n in notes:
        if n.role == "riff_bass":
            out.setdefault(song.spec.bars.index(song.spec.bar_at(n.onset)), []).append(n)
    return {k: sorted(v, key=lambda n: n.onset) for k, v in out.items()}


def test_riff_is_translated_onto_each_chord_root(songs):
    from scripts.music_spec.styles import STYLES
    song = songs["dorian"]
    fig = STYLES["modal_soul_jazz"].default_riff
    assert fig and patterns.parse_riff(fig)
    notes = patterns.play(song, "soul_jazz_riff", "bass", patterns.riff_bass)
    bars = _riff_bars(notes, song)
    at = patterns.readings_by_time(song)
    period = len(patterns.parse_riff(fig))
    for k, ns in bars.items():
        k0 = k % period                     # the same bar of the figure, first time it sounds
        base = bars[k0]
        b0, b0k = song.spec.bars[k0][0], song.spec.bars[k][0]
        assert [round(n.onset - b0k, 6) for n in ns] == [round(n.onset - b0, 6) for n in base]
        shift = {p.pitch - q.pitch for p, q in zip(ns, base)}
        assert len(shift) == 1                                          # translation: one shift for the bar
        assert shift.pop() % 12 == (_root(at(b0k)) - _root(at(b0))) % 12   # by the chord roots' difference
    rules = patterns.check_rules(song, notes, [], "soul_jazz_riff")
    assert rules["riff_translation_exact"] == 1.0 and patterns.rules_broken(rules) == []


def test_riff_line_overrides_the_default_and_round_trips(tmp_path):
    fig = "1 b3 4 5 | b7 5 4 b3"
    spec = lead(tmp_path, "rf", riff=fig, **FIXTURES["dorian"])
    side = json.loads((tmp_path / "rf.lyrics.json").read_text())
    assert side["riff"] == fig and spec.riff == fig
    song = build_song(spec)
    assert song.spec.riff == spec.riff == fig          # F5: _shift_spec carries it through dataclasses.replace
    notes = patterns.play(song, "soul_jazz_riff", "bass", patterns.riff_bass)
    first = _riff_bars(notes, song)[0]
    root = song.spec.bars[0]
    assert [(n.pitch - first[0].pitch) for n in first] == [0, 3, 5, 7]
    assert [round(n.onset - root[0], 6) for n in first] == [0.0, 0.5, 1.0, 1.5]
    with pytest.raises(ValueError, match="riff"):
        compose.build((tmp_path / "rf.lead").read_text().replace(fig, "1 q 5"))


def test_draft_without_riff_reads_none(songs):
    assert songs["blues"].spec.riff is None


def test_style_default_riff_is_checked():
    import dataclasses
    from scripts.music_spec.styles import STYLES, check_profile
    st = STYLES["modal_soul_jazz"]
    assert check_profile(st) == []
    assert any("riff" in p for p in check_profile(dataclasses.replace(st, default_riff="1 zz")))
    assert STYLES["blues"].default_riff is None


# ---------------------------------------------------------------- Task 38: comping, rootless voicings
def _reading(symbols, key, style, i):
    from scripts.music_spec.harmony import analyse, parse_key
    from scripts.music_spec.styles import STYLES
    return analyse(symbols, parse_key(key), STYLES[style]).readings[i], parse_key(key), STYLES[style]


def test_rootless_voicings_sound_the_written_tension():
    r, k, st = _reading(["Dm7", "G7b9", "Cmaj7"], "C", "jazz_standard", 1)
    v = patterns.rootless_voicing(r, k, st)
    assert 8 in {p % 12 for p in v} and all(48 <= p <= 72 for p in v)      # Ab, the flat nine
    assert 7 not in {p % 12 for p in v}                                       # rootless: no G
    assert {11, 5} <= {p % 12 for p in v}                                     # third and seventh
    r, k, st = _reading(["F7#11", "Bb"], "Bb", "jazz_standard", 0)
    v = patterns.rootless_voicing(r, k, st)
    assert 11 in {p % 12 for p in v} and 5 not in {p % 12 for p in v}        # B, the sharp eleven; no F


def test_c13_with_the_13_in_the_melody_keeps_its_b7():
    """Slice-4 fix round 1 ruling: the b7 a major seventh under the melody's 13th is the 13 chord's own rub, not a
    clash; the comp keeps the guide tones (E and Bb) and the rule counts no clash."""
    r, k, st = _reading(["C13", "F"], "F", "jazz_standard", 0)
    for top in (69, 81):                                                      # A4 and A5, the 13th
        v = patterns.rootless_voicing(r, k, st, melody=(top,))
        assert {4, 10} <= {p % 12 for p in v}, v                              # E and Bb kept
        assert all(not patterns._forbidden(p, [top], patterns.rubs(r)) for p in v)
    assert patterns._forbidden(58, [69])                                      # without the exemption: a clash
    assert not patterns._forbidden(58, [69], patterns.rubs(r))                # Bb3 under A4
    assert patterns._forbidden(57, [69], patterns.rubs(r))                    # the doubling rule stands


def test_a_voicing_missing_its_third_breaks_the_guide_tone_rule(songs):
    song = songs["two_five"]
    notes = patterns.play(song, "jazz_swing", "comp", patterns.comp)
    rules = patterns.check_rules(song, notes, [], "jazz_swing")
    assert rules["guide_tones_missing"] == 0 and rules["comp_hits"] > 0
    at = patterns.readings_by_time(song)
    first = min(n.onset for n in notes)
    r = at(first)
    third = next((name_pc(r.root) + x) % 12 for x in (4, 3) if (name_pc(r.root) + x) % 12 in r.pcs)
    sung = {p % 12 for p in patterns._sounding(patterns.melody_of(song), first, first + 1.0)}
    assert third not in sung
    cut = [n for n in notes if not (n.onset == first and n.pitch % 12 == third)]
    rules = patterns.check_rules(song, cut, [], "jazz_swing")
    assert rules["guide_tones_missing"] == 1 and "guide_tones_missing" in patterns.rules_broken(rules)


def test_rootless_voicing_leads_from_the_previous_one():
    r, k, st = _reading(["Dm7", "G7", "Cmaj7"], "C", "jazz_standard", 2)
    a = patterns.rootless_voicing(r, k, st, prev=[50, 53, 55, 59])
    b = patterns.rootless_voicing(r, k, st, prev=[62, 65, 69, 72])
    assert sum(a) / len(a) < sum(b) / len(b)


def test_comp_sounds_every_written_tension_and_never_clashes(songs):
    song = songs["two_five"]
    notes = patterns.play(song, "jazz_swing", "comp", patterns.comp)
    assert notes and all(48 <= n.pitch <= 72 for n in notes)
    rules = patterns.check_rules(song, notes, [], "jazz_swing")
    assert rules["written_tensions_sounded"] == 1.0, rules
    assert rules["comp_clashes"] == 0 and rules["comp_out_of_range"] == 0, rules
    assert patterns.rules_broken(rules) == []


def test_comp_charleston_rhythm(songs):
    song = songs["two_five"]
    notes = [n for n in patterns.play(song, "jazz_swing", "comp", patterns.comp) if n.role == "comp"]
    for b0, blen, _ in song.spec.bars[:-1]:
        pos = sorted({round(n.onset - b0, 6) for n in notes if b0 - 1e-9 <= n.onset < b0 + blen - 1e-9})
        assert 0.0 in pos and 1.5 in pos and set(pos) <= {0.0, 1.5, 2.0}      # 1, the and of 2 (and a change on 3)
        accents = {round(n.onset - b0, 6): n.vel for n in notes if b0 - 1e-9 <= n.onset < b0 + blen - 1e-9}
        assert accents[1.5] == 100 and accents[0.0] == 80


def test_comp_anticipates_a_change_on_a_weak_bar(songs):
    song = songs["dorian"]
    notes = patterns.play(song, "soul_jazz_riff", "comp", lambda c: patterns.comp(c, "anticipate"))
    ant = [n for n in notes if n.role == "comp_ant"]
    assert ant
    at = patterns.readings_by_time(song)
    from scripts.music_spec.meter import hyper_weight
    for n in ant:
        b = song.spec.bar_at(n.onset)
        i = song.spec.bars.index(b)
        assert abs(n.onset - (b[0] + b[1] - 0.5)) < 1e-9 and n.onset + n.dur > b[0] + b[1]   # tied over
        intro_bars = round(song.intro_q / b[1])
        assert hyper_weight(i - intro_bars) < 1 and at(b[0] + b[1]).symbol != at(n.onset).symbol
        assert n.pitch % 12 in at(b[0] + b[1]).pcs | patterns.scale_tones(at(b[0] + b[1]), song.spec.key_at(0),
                                                                            patterns.style_of(song))
    rules = patterns.check_rules(song, notes, [], "soul_jazz_riff")
    assert patterns.rules_broken(rules) == [], rules


# ---------------------------------------------------------------- Task 39: drum kits and the synthetic voices
KITS = {
    "kit_backbeat": {"kick": {0.0: 100, 2.0: 100}, "snare": {1.0: 110, 3.0: 110},
                     "hat": {x / 2: 70 for x in range(8)}},
    "kit_shuffle": {"kick": {0.0: 100, 2.0: 100}, "snare": {1.0: 110, 3.0: 110},
                    "hat": {x / 2: 70 for x in range(8)}},
    "kit_jazz_ride": {"ride": {0.0: 90, 1.0: 90, 1.5: 70, 2.0: 90, 3.0: 90, 3.5: 70}, "hat": {1.0: 80, 3.0: 80}},
    "kit_soul_jazz": {"kick": {0.0: 100, 2.5: 100}, "snare": {1.0: 110, 3.0: 110, 1.5: 30, 3.5: 30},
                      "hat": {x / 2: 70 for x in range(8)}},
}


@pytest.mark.parametrize("kit", sorted(KITS))
def test_kit_positions_per_bar(songs, kit):
    song = songs["two_five"]           # its bars split between two chords: the kit must not care
    hits = patterns.play(song, "jazz_swing", "drums", getattr(patterns, kit))
    assert all(isinstance(h, patterns.DrumHit) for h in hits)
    for b0, blen, _ in song.spec.bars[:-1]:
        bar = [h for h in hits if b0 - 1e-9 <= h.onset_q < b0 + blen - 1e-9]
        got = {}
        for h in bar:
            got.setdefault(h.kind, {})[round(h.onset_q - b0, 6)] = h.vel
        assert got == KITS[kit], (kit, b0)
    last = song.spec.bars[-1][0]
    assert {round(h.onset_q - last, 6) for h in hits if h.onset_q >= last - 1e-9} == {0.0}   # the final downbeat


def test_kit_rules(songs):
    song = songs["blues"]
    hits = patterns.play(song, "blues_shuffle", "drums", patterns.kit_shuffle)
    r = patterns.check_rules(song, [], hits, "blues_shuffle")
    assert r["snare_on_2_4_share"] == 1.0 and patterns.rules_broken(r) == []
    r = patterns.check_rules(song, [], [h for h in hits if not (h.kind == "snare" and h.onset_q == 5.0)],
                             "blues_shuffle")
    assert r["snare_on_2_4_share"] < 1.0 and "snare_on_2_4_share" in patterns.rules_broken(r)
    hits = patterns.play(song, "jazz_swing", "drums", patterns.kit_jazz_ride)
    r = patterns.check_rules(song, [], hits, "jazz_swing")
    assert r["ride_pattern_share"] == 1.0 and patterns.rules_broken(r) == []


def test_electro_drum_render_byte_identical():
    """The electro stem through the new render (two-field hits) is the stem rendered before velocities existed:
    hash captured at b5bb0b52 by exp_output/composer_fundamentals_build/scratch/t39_drum_hash.py."""
    import hashlib
    from scripts.music_symbolic import drums
    hits = [(float(q), "kick") for q in range(16)] + [(float(q), "clap") for q in range(1, 16, 2)]
    y = drums.render(hits, lambda q: q * 0.48, 22050, int(8.5 * 22050), t0=0.1)
    assert hashlib.sha256(y.tobytes()).hexdigest() == \
        "16db65c7efbb23322468d49e2cb6a9c11f18f1948a6630fffc99cfa1c1676124"


def test_drum_velocity_scales_the_amplitude():
    import numpy as np
    from scripts.music_symbolic import drums
    sr = 22050
    for kind in ("snare", "hat", "ride", "kick"):
        soft = drums.render([(0.0, kind, 30)], lambda q: q * 0.5, sr, sr)
        loud = drums.render([(0.0, kind, 100)], lambda q: q * 0.5, sr, sr)
        assert np.max(np.abs(soft)) == pytest.approx(0.3 * np.max(np.abs(loud)), rel=1e-6)
        assert np.max(np.abs(loud)) > 0.05
    a = drums.render([patterns.DrumHit(0.0, "ride", 90)], lambda q: q * 0.5, sr, sr)
    assert np.array_equal(a, drums.render([(0.0, "ride", 90)], lambda q: q * 0.5, sr, sr))   # a DrumHit unpacks


# ---------------------------------------------------------------- the leading note belongs to dominants
@pytest.mark.parametrize("symbols,key,i,leading,melody", [
    (["Am7", "Em6"], "E minor", 0, 3, ()),      # iv in minor: no D#
    (["F#m7b5", "Em6"], "E minor", 0, 3, ()),
    (["Cmaj7", "Gmaj7"], "G", 0, 6, (62,)),     # IV in major: no F#, even with the ninth sung
])
def test_a_chord_that_is_no_dominant_is_not_filled_with_the_leading_note(symbols, key, i, leading, melody):
    r, k, st = _reading(symbols, key, "jazz_standard", i)
    assert r.function != "D"
    for prev in (None, [52, 55, 60, 63], [60, 64, 67, 71]):
        v = patterns.rootless_voicing(r, k, st, prev=prev, melody=melody)
        assert v and leading not in {p % 12 for p in v}, v


def test_the_dominant_and_a_written_tension_keep_the_leading_note():
    r, k, st = _reading(["B7", "Em6"], "E minor", "jazz_standard", 0)
    assert 3 in {p % 12 for p in patterns.rootless_voicing(r, k, st)}            # D#, the third of B7
    r, k, st = _reading(["Cmaj7#11", "Gmaj7"], "G", "jazz_standard", 0)
    assert 6 in {p % 12 for p in patterns.rootless_voicing(r, k, st)}            # F#, written


HOME = dict(key="E minor", style="jazz_standard", bpm=132,
            chords="Em7 | F#m7b5 Am7 | Am7 D7 | Gmaj7 Am7 | Em7 | C7 B7 | F#m7b5 Am7 | Em6",
            pitches=[("E4", "G4", "B4", "E4"), ("G4", "E4", "B3", "E4")])


@pytest.fixture(scope="module")
def home_song(tmp_path_factory):
    d = tmp_path_factory.mktemp("home")
    return build_song(lead(d, "home", **HOME))


def test_the_walking_bass_takes_the_leading_note_only_under_a_dominant(home_song):
    at = patterns.readings_by_time(home_song)
    notes = _walk(home_song)
    bad = [(n.onset, n.pitch, at(n.onset).symbol) for n in notes
           if at(n.onset).function != "D" and n.pitch % 12 == (name_pc(home_song.spec.key_at(n.onset).tonic) - 1) % 12]
    assert notes and not bad, bad


def test_the_home_chord_sits_in_one_octave_wherever_the_line_comes_from(home_song):
    at = patterns.readings_by_time(home_song)
    ones = {(n.onset, n.pitch) for n in _walk(home_song)
            if abs(n.onset % 4) < 1e-9 and at(n.onset).symbol in ("Em6", "Em7")}
    assert len(ones) >= 3 and {p for _, p in ones} == {40}, sorted(ones)         # E2


def test_the_bass_does_not_approach_by_the_leading_note_from_a_chord_that_is_no_dominant(home_song):
    """Wherever the line stands, a non-dominant chord's steps and its approach to the next bass avoid it."""
    bad = []
    for c in patterns.contexts(home_song, "jazz_swing", "bass"):
        if c.reading.function == "D" or c.final:
            continue
        leading = (name_pc(c.key.tonic) - 1) % 12
        for prev in range(*patterns.WALK_RANGE):
            line = patterns.walking_bass(patterns.Ctx(**{**c.__dict__, "prev": (prev,)}))
            bad += [(c.reading.symbol, prev, n.pitch) for n in line
                    if n.pitch % 12 == leading and leading not in c.reading.pcs]
    assert not bad, bad[:5]


def test_a_chord_held_into_the_home_chord_takes_its_octave(home_song):
    """Home reached early, while the section before still reads it as vi: no octave jump at the barline."""
    early = _reading(["Em7", "Gmaj7"], "G", "jazz_standard", 0)[0]
    arrival = _reading(["Em7", "Am7"], "E minor", "jazz_standard", 0)[0]
    assert early.degree == 6 and arrival.degree == 1
    ctx = patterns.contexts(home_song, "jazz_swing", "bass")[0]
    for prev in (28, 30, 33):
        line = patterns.walking_bass(patterns.Ctx(**{**ctx.__dict__, "reading": early, "next_reading": arrival,
                                                     "prev": (prev,)}))
        assert line[0].pitch == 40, (prev, line[0].pitch)


def _two_keys(tmp_path, first, second):
    """A draft whose first four bars are read in G and the rest in E minor (bar 4 may hold the home chord early)."""
    song = dict(HOME, chords=first, key="G", pitches=[("E4", "G4", "B4", "E4")])
    lead(tmp_path, "two", **song)
    text = (tmp_path / "two.lead").read_text(encoding="utf-8")
    text += f"% home\nkey: E minor\nchords: {second}\n~:32\n"
    abc, side = compose.build(text)
    (tmp_path / "two.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "two.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return build_song(load_draft(tmp_path / "two.abc"), transpose=0)    # keep E and G: two octaves in range


HELD = [("Gmaj7 | Am7 D7 | Cmaj7 | F#m7b5 Em7", "Em7 | Am7 | B7 | Em6"),
        ("Gmaj7 | Am7 D7 | Cmaj7 | Am7 Em7", "Em7 | Am7 | B7 | Em6"),
        ("Gmaj7 | Am7 D7 | Am7 | Em7", "Em7 | F#m7b5 | B7 | Em6"),
        ("Gmaj7 | Cmaj7 | B7 | F#m7b5 Em7", "Em6 | Am7 | B7 | Em6")]


def _approaches(song):
    """(chord, approach, the bass actually played next) wherever a piece has room for an approach."""
    notes = sorted(_walk(song), key=lambda n: n.onset)
    out = []
    for c in patterns.contexts(song, "jazz_swing", "bass"):
        inside = [n for n in notes if c.start_q - 1e-9 <= n.onset < c.end_q - 1e-9]
        after = next((n for n in notes if n.onset >= c.end_q - 1e-9), None)
        if len(inside) >= 2 and after is not None:
            out.append((c.reading.symbol, inside[-1].pitch, after.pitch))
    return out


@pytest.mark.parametrize("first,second", HELD)
def test_every_approach_steps_into_the_bass_that_is_played_next(tmp_path, first, second):
    steps = _approaches(_two_keys(tmp_path, first, second))
    assert steps and all(abs(b - a) <= 2 for _, a, b in steps), [s for s in steps if abs(s[2] - s[1]) > 2]


@pytest.mark.parametrize("name", list(FIXTURES))
def test_approaches_step_into_the_next_bass_in_the_fixtures(songs, name):
    assert all(abs(b - a) <= 2 for _, a, b in _approaches(songs[name]))
