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
