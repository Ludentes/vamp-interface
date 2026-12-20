"""Stage b (part 2): Pianist Transformer performance + map_midi, CPU only. Runs in the Pianist Transformer venv
(adapted from the spike's perform_piano.py):

  CUDA_VISIBLE_DEVICES= PYTHONPATH=/home/newub/w/pianist-transformer/src \
      /home/newub/w/pianist-transformer/.venv/bin/python -I pt_perform.py SCORE.mid OUT_DIR [--seed 0]

Writes OUT_DIR/piano_perf.mid (raw performance), OUT_DIR/piano_mapped.mid (score-tick notes with the model's
velocities, durations, chord asynchrony and pedal, plus its per-onset tempo map) and OUT_DIR/perform_log.json.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

PT = Path(os.environ.get("PT_SRC", "/home/newub/w/pianist-transformer/src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    score_path, out = Path(a.score).resolve(), Path(a.out).resolve()
    sys.path.insert(0, str(PT))
    os.chdir(PT)  # the model loads from models/sft relative to the checkout
    import numpy as np
    import torch
    from miditoolkit import MidiFile
    from src.model.generate import batch_performance_render, map_midi
    from src.model.pianoformer import PianoT5Gemma

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    model = PianoT5Gemma.from_pretrained("models/sft/", torch_dtype=torch.bfloat16)
    t1 = time.time()
    res, _ = batch_performance_render(model, [MidiFile(str(score_path))], temperature=1.0, top_p=0.95, device="cpu")
    t2 = time.time()
    res[0].dump(str(out / "piano_perf.mid"))
    mapped = map_midi(MidiFile(str(score_path)), res[0])
    mapped.dump(str(out / "piano_mapped.mid"))
    log = {"seed": a.seed, "threads": a.threads, "temperature": 1.0, "top_p": 0.95, "load_s": round(t1 - t0, 2),
           "render_s": round(t2 - t1, 2), "torch": torch.__version__,
           "n_notes": sum(len(i.notes) for i in mapped.instruments),
           "n_tempo_changes": len(mapped.tempo_changes),
           "n_pedal_events": sum(len(i.control_changes) for i in mapped.instruments)}
    (out / "perform_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
