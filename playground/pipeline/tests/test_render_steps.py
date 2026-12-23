from pathlib import Path

import numpy as np
import soundfile as sf
import subprocess

from playground.pipeline.render_steps import render_midi_steps, step_notes

REPO = Path(__file__).resolve().parents[3]
BUILD = REPO / "exp_output/fundamentals_acceptance/spike_gap_band/builds/jazz_ru_a1_tr5_pexp60fixvib"


def test_step_notes_follow_the_score():
    notes, length_q = step_notes(BUILD)
    assert length_q == 144.0
    assert {n.pitch for n in notes["rhythm"]} == {60}
    assert [(n.onset, n.dur) for n in notes["rhythm"]] == [(n.onset, n.dur) for n in notes["melody"]]
    assert len({n.pitch for n in notes["melody"]}) > 3
    first = [n for n in notes["chords"] if n.onset == 0.0]     # Fm7
    assert {n.pitch % 12 for n in first} == {5, 8, 0, 3} and min(n.pitch for n in first) % 12 == 5


def test_render_midi_steps_plays_all_three(tmp_path):
    files = render_midi_steps(BUILD, tmp_path)
    assert sorted(files) == ["chords", "melody", "rhythm"]
    for name, path in files.items():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, tmp_path / f"{name}.wav"], check=True)
        y, sr = sf.read(tmp_path / f"{name}.wav")
        assert 72.0 <= len(y) / sr <= 76.5 and np.abs(y).max() > 0.02
