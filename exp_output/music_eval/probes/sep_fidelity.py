"""Does separation distort the vocal-side metrics? On the four symbolic songs we have the true wet vocal stem
(<name>/final/stems/<name>_vocal.flac) and the dry vocal; compute register, room, timbre and vocal segments on
(a) the separated vocal of the master, (b) the true wet stem, (c) the dry stem. Writes results/sep_fidelity.json.

    bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/sep_fidelity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval import pitch as P  # noqa: E402
from scripts.music_eval import spectral as S  # noqa: E402
from scripts.music_eval.audio import SR, load, separate, vocal_segments  # noqa: E402


def measure(v):
    segs = vocal_segments(v, SR)
    f0, _ = P.f0_track(v, SR)
    f0 = P.mask_to_segments(f0, segs)
    reg = P.register(f0)
    return {"register_median": reg.get("f0_median_midi"), "register_p90": reg.get("f0_p90_midi"),
            **{f"room_{k}": x for k, x in S.room(v, segs, SR).items()},
            **{f"timbre_{k}": x for k, x in S.timbre(v, f0, SR).items()},
            "longest_vocal_gap_s": S.structure(segs, v, SR).get("longest_vocal_gap_s"), "n_segs": len(segs)}


out = {}
for n in ("en_s5", "ru_s5", "en_S2", "ru_S3"):
    d = ROOT / f"exp_output/music_symbolic/{n}/final"
    sep, _ = separate(str(d / f"{n}.flac"))
    out[n] = {"separated": measure(sep), "true_wet": measure(load(d / "stems" / f"{n}_vocal.flac")),
              "dry": measure(load(d / "stems" / f"{n}_vocal_dry.flac"))}
    print(n, json.dumps(out[n]), flush=True)
(ROOT / "exp_output/music_eval/results/sep_fidelity.json").write_text(json.dumps(out, indent=1))
