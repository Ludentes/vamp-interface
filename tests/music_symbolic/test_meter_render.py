"""The renderer takes any meter meter.Metre supports; MIDI carries the real time signature (composer-fundamentals
design, *Real time signature through MIDI, renderer, guide, caption and the cover driver*; plan Task 24).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_meter_render.py -q
"""
import hashlib
import json
import sys
from pathlib import Path

import mido
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_symbolic import accomp, build, midi_io  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

LYR = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"
# audit p2 render_build_song cases (exp_output/composer_fundamentals/probes/p2_rhythm_meter.py)
EVENTS = {
    "3/4": "the:E4:2 light:G4:2 is:F4:2 low:E4:4 ~:2\nthe:D4:2 night:F4:2 is:E4:2 long:C4:4 ~:2",
    "6/8": "the:E4:1 light:G4:2 is:F4:3 low:E4:4 ~:2\nthe:D4:1 night:F4:2 is:E4:3 long:C4:4 ~:2",
    "5/4": "the:E4:2 light:G4:4 is:F4:4 low:E4:8 ~:2\nthe:D4:2 night:F4:4 is:E4:4 long:C4:8 ~:2",
}


def draft(tmp_path, meter, groups=None, style=None):
    lyr = tmp_path / "two.en.txt"
    lyr.write_text(LYR, encoding="utf-8")
    head = f"meter: {meter}\n" + (f"groups: {groups}\n" if groups else "") + (f"style: {style}\n" if style else "")
    abc, side = compose.build(f"{head}key: C\nbpm: 90\nlyrics: {lyr}\n% verse\nchords: C | G | G7 | C\n"
                              f"{EVENTS[meter]}\n")
    name = meter.replace("/", "_")
    (tmp_path / f"{name}.abc").write_text(abc, encoding="utf-8")
    (tmp_path / f"{name}.lyrics.json").write_text(json.dumps(side), encoding="utf-8")
    return load_draft(tmp_path / f"{name}.abc")


@pytest.mark.parametrize("meter", ["3/4", "6/8"])
def test_build_song_in_three_and_six(tmp_path, meter):
    s = draft(tmp_path, meter)
    song = build_song(s)
    assert {b[2] for b in song.spec.bars} == {tuple(map(int, meter.split("/")))}   # intro/outro keep the meter
    assert song.end_q == song.spec.bars[-1][0] + song.spec.bars[-1][1]
    notes = accomp.accompaniment(song)
    assert accomp.rules_broken(accomp.check_rules(song, notes)) == []


def test_nocturne_left_hand_per_beat_group_in_six_eight(tmp_path):
    song = build_song(draft(tmp_path, "6/8"))
    lh = [n for n in accomp.left_hand(song) if n.role in ("bass", "arp")]
    for b0, blen, _ in song.spec.bars[:-1]:
        here = {round(n.onset - b0, 6): n for n in lh if b0 - 1e-9 <= n.onset < b0 + blen - 1e-9}
        if not here or 0.0 not in here or here[0.0].role != "bass":
            continue      # a bar inside a chord span (the spans here are a bar each)
        assert 1.5 in here                                     # the second dotted-quarter group is struck
        assert here[1.5].pitch == here[0.5].pitch              # and its figure starts again from the bottom


def test_score_midi_carries_three_four(tmp_path):
    song = build_song(draft(tmp_path, "3/4"))
    out = tmp_path / "s.mid"
    midi_io.write_score_midi(accomp.accompaniment(song), accomp.pedal_events(song), song.spec.bpm, out,
                             bars=song.spec.bars)
    ts = [(m.numerator, m.denominator) for tr in mido.MidiFile(str(out)).tracks for m in tr
          if m.type == "time_signature"]
    assert ts == [(3, 4)]
    out = tmp_path / "v.mid"
    midi_io.write_vocal_midi(song.vocal, [(0.0, 90.0)], {}, out, bars=song.spec.bars)
    ts = [(m.numerator, m.denominator) for m in mido.MidiFile(str(out)).tracks[0] if m.type == "time_signature"]
    assert ts == [(3, 4)]


def test_meter_change_writes_an_event_per_change(tmp_path):
    bars = [(0.0, 4.0, (4, 4)), (4.0, 4.0, (4, 4)), (8.0, 3.0, (3, 4)), (11.0, 3.0, (3, 4)), (14.0, 4.0, (4, 4))]
    out = tmp_path / "v.mid"
    midi_io.write_vocal_midi([], [(0.0, 90.0)], {}, out, bars=bars)
    t, ts = 0, []
    for m in mido.MidiFile(str(out)).tracks[0]:
        t += m.time
        if m.type == "time_signature":
            ts.append((t, m.numerator, m.denominator))
    assert ts == [(0, 4, 4), (8 * 480, 3, 4), (14 * 480, 4, 4)]


# sha256 of the score and vocal MIDI of v3_en_c1 (transpose -10) written by the pre-Task-24 code (bars=None), by
# exp_output/composer_fundamentals_build/scratch/t24_midi_hashes.py at 38395877
V3_SCORE_SHA = "e13217237f370f6ff6c8f5ba9d9b034302f6e4bdaff45d4701cfc58f48ff7b1c"
V3_VOCAL_SHA = "9423519d50db3e27dee9da02c41d511f14fd7cfa480ecfacde82d0eec9872cd5"


def test_four_four_midi_bytes_unchanged(tmp_path):
    song = build_song(load_draft(REPO / "data/song_spec/drafts/umka_v3/v3_en_c1.abc"), transpose=-10)
    notes = accomp.accompaniment(song)
    midi_io.write_score_midi(notes, accomp.pedal_events(song), song.spec.bpm, tmp_path / "s.mid", bars=song.spec.bars)
    midi_io.write_vocal_midi(song.vocal, [(0.0, float(song.spec.bpm))], {}, tmp_path / "v.mid", bars=song.spec.bars)
    assert hashlib.sha256((tmp_path / "s.mid").read_bytes()).hexdigest() == V3_SCORE_SHA
    assert hashlib.sha256((tmp_path / "v.mid").read_bytes()).hexdigest() == V3_VOCAL_SHA


def test_groups_survive_build_song(tmp_path):   # Task 21's check, end to end now that 5/4 renders (F5)
    s = draft(tmp_path, "5/4", "3+2")
    song = build_song(s)
    assert song.spec.meter_groups == s.meter_groups == [(0.0, "3+2")]
    assert song.spec.metre_at(song.intro_q + 3.0).weight(3) == 0.75


def test_score_json_meter(tmp_path):
    song = build_song(draft(tmp_path, "5/4", "3+2"))
    assert build.score_meter(song.spec) == [[0.0, "5/4", "3+2"]]
    song = build_song(draft(tmp_path, "6/8"))
    assert build.score_meter(song.spec) == [[0.0, "6/8", None]]


def test_electro_texture_still_needs_four_four(tmp_path):
    song = build_song(draft(tmp_path, "3/4", style="electro_swing"))
    with pytest.raises(ValueError, match="4/4"):
        accomp.electro_swing(song)


def test_three_four_right_hand_support_on_all_three_beats(tmp_path):
    """Ruling (slice 2): in 3/4 the right hand's support may fall on every beat, the waltz accompaniment pattern
    (bass on 1, chords on 2 and 3). A bar whose chord changes on each beat gets support on beats 1, 2 and 3 while
    the voice sings (plan slice 4 pins it)."""
    lyr = tmp_path / "w.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    abc, side = compose.build(f"meter: 3/4\nkey: C\nbpm: 90\nlyrics: {lyr}\n% verse\n"
                              "chords: C | C | C F G7 | C | C | C | C F G7 | C\n"
                              "~:12 the:E4:2 light:G4:2 is:A4:2 low:G4:6\n"
                              "~:12 the:E4:2 night:G4:2 is:A4:2 long:G4:6\n")
    (tmp_path / "w.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "w.lyrics.json").write_text(json.dumps(side), encoding="utf-8")
    song = build_song(load_draft(tmp_path / "w.abc"))
    rh = accomp.right_hand(song, accomp.left_hand(song))
    split = [b0 for b0, _, _ in song.spec.bars if len([c for c in song.chords if b0 <= c.time < b0 + 3]) == 3]
    assert split
    for b0 in split:
        assert {round(n.onset - b0, 6) for n in rh if n.role == "support" and b0 <= n.onset < b0 + 3} == {0.0, 1.0, 2.0}
