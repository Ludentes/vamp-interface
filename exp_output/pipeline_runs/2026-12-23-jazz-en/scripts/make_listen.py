"""Listening MP3s: 320k, no metadata, all at -14 LUFS with the peak at or under -1 dBFS. Usage: make_listen.py OUT_DIR NAME=AUDIO..."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pyloudnorm as pyln, soundfile as sf
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
items = [a.split("=", 1) for a in sys.argv[2:]]; data = {}
for n, p in items:
    y, sr = sf.read(p, always_2d=True); lufs = pyln.Meter(sr).integrated_loudness(y)
    data[n] = (y, sr, lufs, min(-14 - lufs, -1 - 20 * np.log10(np.abs(y).max())))
target = min(l + g for _, _, l, g in data.values())      # the same loudness for every file, set by the one with least headroom
for n, (y, sr, l, _) in data.items():
    y = y * 10 ** ((target - l) / 20)
    with tempfile.NamedTemporaryFile(suffix=".wav") as t:
        sf.write(t.name, y, sr, subtype="PCM_24")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", t.name, "-map_metadata", "-1", "-codec:a", "libmp3lame", "-b:a", "320k", str(out / f"{n}.mp3")], check=True)
    print(n, f"{target:.1f} LUFS, peak {20*np.log10(np.abs(y).max()):.1f} dBFS, {len(y)/sr:.0f} s")
