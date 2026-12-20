"""p3 helper: guide length vs JSON seconds; piano stem slice offset (correlate guide-minus-vocal with the stem)."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

out, build = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((out / "probe_acc-build.json").read_text())
y, sr = sf.read(m["audio"])
print("acc-build: samples", len(y), "JSON seconds*SR", round(m["seconds"] * sr), "shift_s", m["shift_s"])
print("paths absolute:", all(Path(m[k]).is_absolute() for k in ("audio", "score_midi", "vocal_stem", "build")))
pst = next((build / "final/stems").glob("*_piano.flac"))
p, psr = sf.read(pst)
print("piano stem s", len(p) / psr, "guide s", len(y) / sr, "-> padded tail s", max(0, len(y) / sr - (len(p) / psr - m["shift_s"])))
