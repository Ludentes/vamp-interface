"""Write NAME_score_sung.mid for an existing guide: the guide's score MIDI without breath notes, on the guide's own
time origin (shift_s from NAME.json), so the guide audio and the takes made from it stay valid.
Review r2 M1: guides rendered before the fix carry the "AP" breaths as pitched notes in the score MIDI.
Usage: python sung_score.py GUIDE.json [...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from render_guides import midi_notes, sung_notes, write_midi  # noqa: E402

for g in sys.argv[1:]:
    meta = json.loads(Path(g).read_text())
    build = Path(meta["build"])
    score = json.loads((build / "logs/score.json").read_text())
    notes = sung_notes(midi_notes(build / "midi/vocal_plain.mid"), score)
    out = Path(meta["score_midi"]).with_name(f"{meta['name']}_score_sung.mid")
    write_midi(notes, meta["shift_s"], meta["bpm"], out)
    print(out, len(notes), "sung notes of", meta["n_notes"])
