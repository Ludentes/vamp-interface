"""Symbolic spike, step 3b: Pianist Transformer performance + Expressive Tempo Mapping (map_midi), CPU only.

  piano_perf.mid      raw performance (real-time, normalised 120 bpm / 500 tpb: 1 tick = 1 ms)
  piano_mapped.mid    map_midi output: score-tick notes + rubato tempo map (the shared tempo map)
  tempo_map.json      the tempo map as (tick, quarter, bpm) and as anchors (quarter -> seconds)
  perform_log.json    seed, timing, drift of the integer-bpm map vs the raw performance

Run with the Pianist Transformer venv, from anywhere:
  PT=/home/newub/w/pianist-transformer/src
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PT /home/newub/w/pianist-transformer/.venv/bin/python perform_piano.py PROJECT_DIR [--seed 0]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from miditoolkit import MidiFile

PT = Path(os.environ.get("PT_SRC", "/home/newub/w/pianist-transformer/src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.project)
    os.chdir(PT)  # the model loads from models/sft relative to the repo
    from src.model.generate import batch_performance_render, map_midi
    from src.model.pianoformer import PianoT5Gemma

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    import random
    random.seed(a.seed)
    torch.set_num_threads(8)
    t0 = time.time()
    model = PianoT5Gemma.from_pretrained("models/sft/", torch_dtype=torch.bfloat16)
    score = MidiFile(str(out / "piano_score.mid"))
    t1 = time.time()
    res, _ = batch_performance_render(model, [score], temperature=1.0, top_p=0.95, device="cpu")
    t2 = time.time()
    perf = res[0]
    perf.dump(str(out / "piano_perf.mid"))
    mapped = map_midi(MidiFile(str(out / "piano_score.mid")), perf)
    mapped.dump(str(out / "piano_mapped.mid"))
    mapped = MidiFile(str(out / "piano_mapped.mid"))  # re-read: the in-memory object has a stale max_tick

    tpb = mapped.ticks_per_beat
    tempos = [(t.time, t.time / tpb, t.tempo) for t in mapped.tempo_changes]
    # anchors: seconds at each tempo change, integrating the map
    secs, anchors = 0.0, []
    for i, (tick, q, bpm) in enumerate(tempos):
        anchors.append((q, secs))
        if i + 1 < len(tempos):
            secs += (tempos[i + 1][1] - q) * 60.0 / bpm
    # drift: mapped note onsets (seconds via tempo map) vs raw performance onsets (sorted the same way)
    t2s = mapped.get_tick_to_time_mapping()
    m_on = sorted(t2s[n.start] for n in mapped.instruments[0].notes)
    from src.utils.midi import normalize_midi
    p_on = sorted(n.start / 1000.0 for n in normalize_midi(perf).instruments[0].notes)
    drift = np.abs(np.array(m_on) - np.array(p_on)) * 1000 if len(m_on) == len(p_on) else None
    (out / "tempo_map.json").write_text(json.dumps({
        "ticks_per_beat": tpb,
        "tempo_changes": [{"tick": t, "quarter": q, "bpm": b} for t, q, b in tempos],
        "anchors_quarter_to_sec": anchors,
        "bpm_min": min(b for _, _, b in tempos), "bpm_max": max(b for _, _, b in tempos),
        "bpm_median": float(np.median([b for _, _, b in tempos])),
    }, indent=1))
    log = {"seed": a.seed, "load_s": t1 - t0, "render_s": t2 - t1, "n_notes": len(m_on),
           "n_tempo_changes": len(tempos),
           "map_vs_perf_onset_ms": None if drift is None else
           {"median": float(np.median(drift)), "p95": float(np.percentile(drift, 95)), "max": float(drift.max())},
           "perf_duration_s": p_on[-1] if p_on else None, "mapped_duration_s": m_on[-1] if m_on else None}
    (out / "perform_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
