"""Chromatic test scales for the pitch-digit check (.venv-music).

MIDI 45..81 (A2..A5), each note 0.8 s (4 code frames) with 0.2 s of silence after it, starting on a code boundary
(1.0 s per note = 5 code frames), dry, no accompaniment. Three sources: sine, a bright sawtooth-like additive tone,
and a sung-vowel-like tone (harmonics shaped by two formants, light vibrato). Written to audio/clips/scale_*.npy
plus results/scale_notes.json (onset, offset, midi).
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
SR = 48000
NOTES = list(range(45, 82))


def tone(f0, dur, kind):
    t = np.arange(int(dur * SR)) / SR
    if kind == "vowel":
        f = f0 * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))
    else:
        f = np.full_like(t, f0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    if kind == "sine":
        y = np.sin(ph)
    else:
        y = np.zeros_like(t)
        for h in range(1, 40):
            fh = h * f0
            if fh > 16000:
                break
            if kind == "saw":
                a = 1.0 / h
            else:  # "ah"-like formants around 800 and 1200 Hz, plus a 2800 Hz singer's formant
                a = sum(g / (1 + ((fh - fc) / bw) ** 2) for fc, bw, g in ((800, 120, 1.0), (1200, 150, 0.7),
                                                                         (2800, 300, 0.3))) + 0.02
            y += a * np.sin(h * ph)
    env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.05))
    return (y / (np.abs(y).max() + 1e-9) * 0.3 * env).astype(np.float32)


def main():
    out = HERE / "audio" / "clips"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for kind in ("sine", "saw", "vowel"):
        sig = np.zeros(int(len(NOTES) * SR + SR), np.float32)
        for i, m in enumerate(NOTES):
            a = i * SR
            seg = tone(440.0 * 2 ** ((m - 69) / 12), 0.8, kind)
            sig[a:a + len(seg)] += seg
            if kind == "sine":
                meta.append({"on": float(i), "off": float(i + 0.8), "midi": m})
        np.save(out / f"scale_{kind}.npy", np.stack([sig, sig]))
    (HERE / "results" / "scale_notes.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
