"""Swing ratio of audio, as in the electro-swing run's timing_probe.swing (same peak rule), on the mix only.
Beat grid: librosa beat tracker started at --bpm on the full mix. For each beat interval the strongest onset-strength
peak at beat phase 0.3-0.8 (kept when it rises PEAK_K x the take's MAD above the interval's median) is the off-beat
eighth at phase p; ratio = p / (1 - p) (straight 1.0, triplet swing 2.0). Median over found eighths; n = how many.
Usage: .venv-music/bin/python swing_probe.py BPM OUT.json label=AUDIO ..."""
import json
import sys

import librosa
import numpy as np

SR, HOP, PEAK_K = 22050, 256, 2.0
FPS = SR / HOP


def swing(path, bpm):
    y, _ = librosa.load(path, sr=SR, mono=True)
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    e = e / (e.max() + 1e-9)
    _, bf = librosa.beat.beat_track(onset_envelope=e, sr=SR, hop_length=HOP, start_bpm=bpm, tightness=200)
    beats = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
    mad = np.median(np.abs(e - np.median(e))) + 1e-9
    ph = []
    for b0, b1 in zip(beats[:-1], beats[1:]):
        i0, i1 = int(b0 * FPS), int(b1 * FPS)
        if i1 - i0 < 8:
            continue
        seg = e[i0:i1]
        n = len(seg)
        lo, hi = int(0.3 * n), int(0.8 * n)
        j = lo + int(np.argmax(seg[lo:hi]))
        if seg[j] - np.median(seg) > PEAK_K * mad:
            ph.append(j / n)
    tempo = float(60.0 / np.median(np.diff(beats))) if len(beats) > 2 else None
    if not ph:
        return {"ratio": None, "n": 0, "tempo": tempo}
    p = float(np.median(ph))
    return {"ratio": round(p / (1 - p), 3), "phase": round(p, 3), "n": len(ph), "tempo": round(tempo, 1)}


if __name__ == "__main__":
    bpm, out = float(sys.argv[1]), sys.argv[2]
    res = {}
    for a in sys.argv[3:]:
        lab, path = a.split("=", 1)
        res[lab] = swing(path, bpm)
        print(lab, res[lab], flush=True)
    json.dump(res, open(out, "w"), indent=1)
