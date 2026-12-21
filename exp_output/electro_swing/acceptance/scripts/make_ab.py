"""Blind weak-beat A/B pairs: each final pick (pushed guide) against its seed-matched no-push twin cover (same cell,
same seed, guide differs only at the pushed syllables). Same excerpt per pair: guide time 0-40 s (intro bar, verse 1
with its pushes, chorus 1, the start of verse 2), 0.3 s fades, gain-matched to -16 LUFS integrated (pyloudnorm, gain
only), 320 kbps MP3, metadata stripped. Trials are shuffled and named trial_NN_A/B; the pushed take is on side A in half the
trials (shuffled); the key goes to results/weak_beat_ab_key.md only. Question for the listener: which has the better groove?
Usage (harness env): python make_ab.py PUSHED_LABEL=TWIN_LABEL ...      (labels = take tags)
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

A = Path(__file__).resolve().parents[1]
REPO = A.parents[2]
OUT = REPO / "exp_output/music_symbolic/finals/mp3_electro_swing/weak_beat_ab"
OUT.mkdir(parents=True, exist_ok=True)
T0, T1, FADE, LUFS = 0.0, 40.0, 0.3, -16.0
rng = random.Random(20261221)
pairs = [a.split("=") for a in sys.argv[1:]]
rng.shuffle(pairs)


def excerpt(label, dst):
    m = json.loads((A / "takes" / f"{label}.json").read_text())
    y, sr = sf.read(m["audio"], always_2d=True)
    y = y[int(T0 * sr):int(T1 * sr)].copy()
    f = int(FADE * sr)
    ramp = np.linspace(0, 1, f)[:, None]
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    loud = pyln.Meter(sr).integrated_loudness(y)
    y = y * 10 ** ((LUFS - loud) / 20)
    peak = float(np.max(np.abs(y)))
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "x.wav"
        sf.write(w, y.astype(np.float32), sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(w), "-map_metadata", "-1",
                        "-fflags", "+bitexact", "-flags:a", "+bitexact", "-codec:a", "libmp3lame", "-b:a", "320k",
                        str(dst)], check=True)
    return round(loud, 2), round(peak, 3)


key = ["| trial | A | B | pushed side | loudness before (A / B LUFS) | peak after gain (A / B) |", "|---|---|---|---|---|---|"]
flip = [i % 2 for i in range(len(pairs))]      # pushed take on A in half the trials, B in the other half
rng.shuffle(flip)
for i, (pushed, twin) in enumerate(pairs, 1):
    sides = [("pushed", pushed), ("twin", twin)]
    if flip[i - 1]:
        sides.reverse()
    info = []
    for side, (kind, lab) in zip("AB", sides):
        info.append(excerpt(lab, OUT / f"trial_{i:02d}_{side}.mp3"))
    key.append(f"| {i:02d} | {sides[0][1]} | {sides[1][1]} | {'A' if sides[0][0] == 'pushed' else 'B'} | "
               f"{info[0][0]} / {info[1][0]} | {info[0][1]} / {info[1][1]} |")
(A / "results/weak_beat_ab_key.md").write_text(
    "# Weak-beat A/B key (keep from the listener)\n\nExcerpt: guide time 0-40 s, -16 LUFS, 320 kbps.\n\n" + "\n".join(key) + "\n")
print(f"{len(pairs)} trials -> {OUT}")
