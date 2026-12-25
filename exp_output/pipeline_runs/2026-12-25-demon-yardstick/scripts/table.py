"""Medians of eight takes per cell, control beside the DEMON cells; paired by seed. Usage: python3 scripts/table.py"""
import json, statistics as st
from pathlib import Path
H = Path(__file__).parents[1]; C = H.parent / "2026-12-24-rewrite"
cells = [("control bl_new", C, "bl_new")] + [(c, H, c) for c in ("dm_match", "dm_dcw", "dm_own")]
M = [("words", "intelligibility", "word_recall"), ("words (Whisper)", "intelligibility.asr.whisper", "word_recall"), ("notes", "melody", "notes_right"), ("tune starts", "melody", "onset_f1_100ms"),
     ("SongEval", "aesthetics.songeval", "mean"), ("AudioBox PQ", "aesthetics.audiobox", "PQ"), ("skipped lines, sum", "completeness", "skipped_lines"), ("repeated lines, sum", "completeness", "repeated_lines"),
     ("clicks", "artifacts", "clicks"), ("clipped", "artifacts", "clipped_samples"), ("buzz dB", "timbre", "hf_hnr_db"), ("ringing dB", "timbre", "peak_ringing_db"), ("reverb ms", "room", "decay_ms")]
def get(d, path, k):
    d = d["dims"]
    for p in path.split("."): d = d[p]
    return d[k]
rows = {n: [json.loads((r / f"results/harness/{c}_s{s}.json").read_text()) for s in range(1, 9)] for n, r, c in cells}
print("| Measure | " + " | ".join(rows) + " |\n|" + "---|" * (len(rows) + 1))
for name, p, k in M:
    out = []
    for n, ds in rows.items():
        v = [get(d, p, k) or 0 for d in ds]
        out.append(str(sum(v)) if "sum" in name else f"{st.median(v):.3g} ({min(v):.3g} to {max(v):.3g})")
    print(f"| {name} | " + " | ".join(out) + " |")
