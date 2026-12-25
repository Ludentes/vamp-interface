"""What the band of each published version actually plays (the lessons' claims are about sound, not chord symbols).
Reads the builds `make_song` leaves in work/umka-jazz/builds."""
import json
from pathlib import Path

import mido
import pytest

from playground.pipeline.make_song import OUT, WORK
from scripts.music_spec.spec import parse_chord

SONG = json.loads((OUT / "song.json").read_text(encoding="utf-8"))
VARIANTS = {v["id"]: v for v in SONG["variants"]}
D_SHARP, E2 = 3, 40


def played(variant_id):
    """[(onset in quarters, MIDI pitch)] of the band's piano."""
    midi = mido.MidiFile(WORK / "builds" / variant_id / "midi/piano_score.mid")
    out = []
    for track in midi.tracks:
        t = 0
        for event in track:
            t += event.time
            if event.type == "note_on" and event.velocity:
                out.append((t / midi.ticks_per_beat, event.note))
    return out


def budit(variant):
    """(start, end) of the last «будит»."""
    notes = variant["melody"]
    i = max(i for i, n in enumerate(notes) if n["syllable"] == "бу")
    return notes[i]["onset_q"] - 0.1, notes[i + 1]["onset_q"] + notes[i + 1]["dur_q"]


@pytest.mark.parametrize("variant_id", ["dominant-iv", "dominant-i"])
def test_no_leading_note_sounds_under_budit_without_the_dominant(variant_id):
    start, end = budit(VARIANTS[variant_id])
    under = [p % 12 for t, p in played(variant_id) if start <= t < end]
    assert under and D_SHARP not in under


def test_the_original_does_play_it_there_and_steps_up_to_home():
    start, end = budit(VARIANTS["original"])
    notes = played("original")
    assert D_SHARP in [p % 12 for t, p in notes if start <= t < end]
    home = next(c["onset_q"] for c in VARIANTS["original"]["chords"] if c["onset_q"] >= start and c["plain"]["en"] == "home")
    bass = [p for t, p in sorted(notes) if home - 1.1 < t <= home + 0.01 and p < 48]
    assert bass == [E2 - 1, E2]


@pytest.mark.parametrize("variant_id", list(VARIANTS))
def test_only_a_dominant_or_a_chord_that_writes_it_sounds_the_keys_leading_note(variant_id):
    chords = VARIANTS[variant_id]["chords"]
    notes = played(variant_id)
    bad = []
    for chord, after in zip(chords, chords[1:] + [{"onset_q": SONG["length_q"]}]):
        t0, t1 = chord["onset_q"], after["onset_q"]
        # the middle is in G major, the rest in E minor; `same-middle` stays in E minor
        leading = 6 if 72 <= t0 < 104 and variant_id != "same-middle" else D_SHARP
        if chord["function"] == "D" or leading in parse_chord(t0, chord["symbol"]).pcs:
            continue
        bad += [(chord["symbol"], t, p) for t, p in notes if t0 <= t < t1 - 0.05 and p % 12 == leading]
    assert not bad, bad


def test_the_home_chord_sits_in_the_same_octave_in_every_version():
    """Wherever the song as written is on its home chord, so a listener compares like with like."""
    home = {c["onset_q"] for c in VARIANTS["original"]["chords"] if c["symbol"].startswith("Em")}
    heard, replaced = {}, set()
    for variant_id, variant in VARIANTS.items():
        notes = played(variant_id)
        for chord in variant["chords"]:
            if chord["onset_q"] in home and parse_chord(chord["onset_q"], chord["symbol"]).root != E2 % 12:
                replaced.add(variant_id)
            elif chord["onset_q"] in home:
                bass = min(p for t, p in notes if abs(t - chord["onset_q"]) < 0.02)
                heard.setdefault(chord["onset_q"], {})[variant_id] = bass
    assert len(heard) == len(home) and {p for by in heard.values() for p in by.values()} == {E2}, heard
    assert replaced == {"half-close", "surprise"}       # the two versions that put another chord in place of home
