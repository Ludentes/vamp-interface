"""Smoke probe only (NOT the sweep metric; the sweep is scored by scripts/music_eval): does the take follow the
score melody? pyin f0 on the take (mixture, no separation), compared frame by frame with the score MIDI notes.

Reports, over frames inside score notes where pyin finds voicing:
  acc50      |cents error| <= 50
  acc50_oct  same, octave folded
  voiced     share of in-note frames that pyin calls voiced
Usage: python probe_melody_smoke.py SCORE_MIDI AUDIO [AUDIO ...]
"""
import sys

import librosa
import mido
import numpy as np

HOP, SR = 256, 22050


def notes(path):
    mf = mido.MidiFile(path)
    out, on, t, tempo = [], {}, 0.0, 500000
    for m in mido.merge_tracks(mf.tracks):
        if m.time:
            t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo":
            tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0:
            on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on:
            out.append((on.pop(m.note), t, m.note))
    return out


def score(midi, audio):
    y, _ = librosa.load(audio, sr=SR, mono=True)
    f0, vflag, _ = librosa.pyin(y, fmin=110, fmax=900, sr=SR, hop_length=HOP)
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    ref = np.full_like(f0, np.nan)
    for on, off, p in notes(midi):
        m = (times >= on + 0.05) & (times < off - 0.02)
        ref[m] = p
    inn = ~np.isnan(ref)
    v = inn & vflag & ~np.isnan(f0)
    cents = 1200 * np.log2(f0[v] / (440 * 2 ** ((ref[v] - 69) / 12)))
    fold = (cents + 600) % 1200 - 600
    return {"voiced": float(v.sum() / max(1, inn.sum())), "acc50": float(np.mean(np.abs(cents) <= 50)),
            "acc50_oct": float(np.mean(np.abs(fold) <= 50)), "median_cents": float(np.median(cents))}


if __name__ == "__main__":
    for a in sys.argv[2:]:
        r = score(sys.argv[1], a)
        print(f"{a.rsplit('/', 1)[-1]:70s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
