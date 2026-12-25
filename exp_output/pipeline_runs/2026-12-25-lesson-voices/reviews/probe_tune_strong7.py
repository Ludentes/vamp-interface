"""Read-only probe: 'notes right' for the strong-heads control on the Russian jazz (missing from heads_off/results/tune.json).
Same method as scripts/number_guide/tune_check.py, CPU only, writes nothing but stdout.
  CUDA_VISIBLE_DEVICES="" nice -n 19 .venv-music/bin/python probe_tune_strong7.py"""
import json, statistics as st, sys
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
R = Path("/home/newub/w/vamp-interface"); sys.path.insert(0, str(R))
from scripts.music_eval import pitch as P
from scripts.music_eval.evaluate import SR
H = R / "exp_output/number_guide/heads_off"
N = P.read_midi_notes(json.loads((H / "takes/base_s1.json").read_text())["score_midi"])
for arm in ("strong7", "base"):
    out = []
    for s in range(1, 9):
        d = json.loads((H / f"results/harness/{arm}_s{s}.json").read_text())
        z = np.load(R / f"exp_output/music_eval/cache/sep/{d['sha256']}.npz")["vocal"]
        z = z if z.ndim == 1 else z.mean(0 if z.shape[0] < 9 else 1)
        f = P.mask_to_segments(P.f0_track(z, SR)[0], d["vocal_segments"]); off = d["dims"]["melody"].get("global_offset_s") or 0.0
        m = 69 + 12 * np.log2(f / 440); h = []
        for a, b, p in N:
            x = m[max(0, int((a + off) / .01)):max(0, int((b + off) / .01))]; x = x[~np.isnan(x)]
            if len(x) > 3: h.append(abs(np.median(x) - p) < .5)
        out.append(float(np.mean(h))); print(arm, s, round(out[-1], 3), round(len(h) / len(N), 3), flush=True)
    print("MEDIAN", arm, round(st.median(out), 3), flush=True)
