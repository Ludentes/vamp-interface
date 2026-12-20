"""Probe p1: render_guides.vibrato math. Applies vibrato() to a steady 220 Hz sine and measures
(a) the delay range (>= 0, max), (b) the instantaneous pitch deviation in cents (up / down peaks) via the analytic
signal, (c) the mean time shift vs the input (cross-correlation of envelopes on a gated tone).
Run: uv run --no-project --with numpy --with soundfile --with librosa --with mido --with scipy python -I p1_vibrato.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import render_guides as RG  # noqa: E402

SR = RG.SR
for cents in (30, 40, 50, -30):
    A = (2 ** (cents / 1200) - 1) / (2 * np.pi * 5.5)
    n = np.arange(SR * 2)
    d = (A * (1 + np.sin(2 * np.pi * 5.5 * n / SR))) * SR
    x = np.sin(2 * np.pi * 220 * n / SR)
    y = RG.vibrato(x, cents)
    ph = np.unwrap(np.angle(hilbert(y)))
    f = np.diff(ph) * SR / (2 * np.pi)
    f = f[SR // 4:-SR // 4]
    c = 1200 * np.log2(f / 220)
    print(f"cents={cents:+}: delay min {d.min():.2f} max {d.max():.2f} samples ({d.max() / SR * 1e3:.2f} ms), "
          f"mean {d.mean() / SR * 1e3:.2f} ms; measured dev up {c.max():+.1f} c, down {c.min():+.1f} c")
# onset shift on a gated tone burst (what the score MIDI alignment sees)
x = np.zeros(SR * 3)
x[SR:SR * 2] = np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
y = RG.vibrato(x, 50)
on_x = np.argmax(np.abs(x) > 0.5)
on_y = np.argmax(np.abs(y) > 0.5)
print(f"onset shift for 50 c: {(on_y - on_x) / SR * 1e3:.2f} ms (score MIDI tick at 66 bpm = {60 / 66 / 480 * 1e3:.2f} ms)")
