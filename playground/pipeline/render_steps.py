"""The song view's early steps as sound: chords alone, the rhythm on one note, the melody, each on the build's piano."""
from __future__ import annotations

import json
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np
import soundfile as sf

from playground.pipeline.export import encode
from scripts.music_spec.spec import parse_chord
from scripts.music_symbolic.build import SALAMANDER, SFIZZ, SR, run
from scripts.music_symbolic.midi_io import write_score_midi

Note = namedtuple("Note", "onset dur pitch vel")
RHYTHM_PITCH = 60
TAIL_S = 4.0   # as the mix: the last chord rings out


def step_notes(build_dir: Path) -> tuple[dict[str, list[Note]], float]:
    """-> ({"chords", "rhythm", "melody"}: notes in quarters, the song's length in quarters), from logs/score.json."""
    score = json.loads((Path(build_dir) / "logs/score.json").read_text(encoding="utf-8"))
    end_q = score["form"]["song_quarters"]
    sung = [v for v in score["vocal"] if v["kind"] != "breath"]
    melody = [Note(v["onset_q"], v["dur_q"], v["pitch"], 90) for v in sung]
    rhythm = [n._replace(pitch=RHYTHM_PITCH) for n in melody]
    chords = []
    ends = [t for t, _ in score["chords"][1:]] + [end_q]
    for (t, symbol), end in zip(score["chords"], ends):
        c = parse_chord(t, symbol)
        pitches = [36 + c.bass] + [55 + (pc - 55) % 12 for pc in sorted(c.pcs)]   # bass, then the chord above G3
        chords += [Note(t, end - t, p, 70) for p in pitches]
    return {"chords": chords, "rhythm": rhythm, "melody": melody}, end_q


def render_midi_steps(build_dir: Path, out: Path) -> dict[str, Path]:
    """Render the three step files into `out` as .m4a, on the song's clock: same bpm, same length as the mix, the
    piano's attack latency removed by the shift the mix measured."""
    build_dir, out = Path(build_dir), Path(out)
    notes, end_q = step_notes(build_dir)
    bpm = float(json.loads((build_dir / "logs/score.json").read_text(encoding="utf-8"))["bpm"])
    shift_ms = json.loads((build_dir / "logs/mix.json").read_text(encoding="utf-8"))["piano_shift_ms"]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    with tempfile.TemporaryDirectory() as td:
        for name, part in notes.items():
            mid, raw, cut = (Path(td) / f"{name}{ext}" for ext in (".mid", ".raw.wav", ".wav"))
            write_score_midi(part, [], bpm, mid)
            run([SFIZZ, "--sfz", SALAMANDER, "--midi", mid, "--wav", raw, "-s", str(SR)], Path(td) / f"{name}.log")
            y, sr = sf.read(str(raw), always_2d=True, dtype="float32")
            start = int(round(shift_ms / 1000 * sr))
            want = int((end_q * 60.0 / bpm + TAIL_S) * sr)
            y = y[start:start + want]
            y = np.pad(y, ((0, want - len(y)), (0, 0)))   # sfizz stops with the last note; the song does not
            fade = min(len(y), sr)
            y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")[:, None] ** 2
            sf.write(cut, y, sr, subtype="PCM_24")
            files[name] = out / f"{name}.m4a"
            encode(cut, files[name])
    return files
