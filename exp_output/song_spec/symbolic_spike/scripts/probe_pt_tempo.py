"""Probe: does Pianist Transformer follow the score MIDI's tempo? Feeds the same piano_score.mid re-timed to
several bpm values and reports the performed tempo (score quarters per minute, median over the map).

  CUDA_VISIBLE_DEVICES= PYTHONPATH=/home/newub/w/pianist-transformer/src \
      /home/newub/w/pianist-transformer/.venv/bin/python probe_pt_tempo.py PROJECT_DIR > PROJECT_DIR/probe_pt_tempo.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from miditoolkit import MidiFile, TempoChange

out = Path(sys.argv[1]).resolve()
os.chdir(os.environ.get("PT_SRC", "/home/newub/w/pianist-transformer/src"))
from src.model.generate import batch_performance_render, map_midi  # noqa: E402
from src.model.pianoformer import PianoT5Gemma  # noqa: E402

torch.set_num_threads(8)
model = PianoT5Gemma.from_pretrained("models/sft/", torch_dtype=torch.bfloat16)
rows = []
for bpm in (40, 66, 100, 132):
    for seed in (0, 1):
        torch.manual_seed(seed)
        s = MidiFile(str(out / "piano_score.mid"))
        s.tempo_changes = [TempoChange(bpm, 0)]
        tmp = out / f"_probe_{bpm}.mid"
        s.dump(str(tmp))
        s = MidiFile(str(tmp))
        res, _ = batch_performance_render(model, [s], temperature=1.0, top_p=0.95, device="cpu")
        m = map_midi(MidiFile(str(tmp)), res[0])
        b = [t.tempo for t in m.tempo_changes]
        rows.append({"score_bpm": bpm, "seed": seed, "perf_bpm_median": float(np.median(b)),
                     "perf_bpm_min": min(b), "perf_bpm_max": max(b)})
        print(rows[-1], flush=True)
        tmp.unlink()
print(json.dumps(rows))
