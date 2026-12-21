"""Throwaway swing retime of a straight guide (timing spike, arm 3): every beat's second eighth is delayed so the
long/short eighth ratio is RATIO (1.5 by default: the first eighth gets 0.6 of the beat, the second 0.4).

The guide's t=0 is a bar line (guide.py starts it on a bar), so the beat grid is k * 60/bpm. The whole guide mix
(vocal + bass/stabs + drums) is warped by a phase vocoder with a time-varying rate (librosa's algorithm with
arbitrary source frame positions): beat phase p < 0.5 -> p * 2r/(1+r), p >= 0.5 -> r/(1+r) + (p-0.5) * 2/(1+r).
The length is unchanged. The score MIDI is warped with the same map, so kappa and note checks use the swung times.
Phasey at the seams by design of a throwaway: it only answers "does a swung guide make ACE swing".

Usage (harness env): python retime_swing.py GUIDE_full.json [--ratio 1.5] -> <name>_swing15_full{.json,_guide.flac,_score_sung.mid}
"""
import argparse
import json
from pathlib import Path

import librosa
import mido
import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("guide")
ap.add_argument("--ratio", type=float, default=1.5)
a = ap.parse_args()
g = json.loads(Path(a.guide).read_text())
bpm, r = g["bpm"], a.ratio
beat = 60.0 / bpm
first = r / (1 + r)                      # share of the beat the first eighth gets after the retime


def warp(t):
    """straight time -> swung time"""
    t = np.asarray(t, dtype=float)
    k, p = np.floor(t / beat), (t / beat) % 1.0
    q = np.where(p < 0.5, p * 2 * first, first + (p - 0.5) * 2 * (1 - first))
    return (k + q) * beat


def unwarp(t):
    """swung time -> straight time"""
    t = np.asarray(t, dtype=float)
    k, q = np.floor(t / beat), (t / beat) % 1.0
    p = np.where(q < first, q / (2 * first), 0.5 + (q - first) / (2 * (1 - first)))
    return (k + p) * beat


y, sr = sf.read(g["audio"], always_2d=True)
y = y.mean(1).astype(np.float32)
n_fft, hop = 2048, 256
D = librosa.stft(y, n_fft=n_fft, hop_length=hop)
n_out = D.shape[1]
src_frames = unwarp(np.arange(n_out) * hop / sr) * sr / hop          # fractional source frame per output frame
src_frames = np.clip(src_frames, 0, D.shape[1] - 2)
phi_adv = np.linspace(0, np.pi * hop, D.shape[0])                    # expected phase advance per hop
out = np.zeros((D.shape[0], n_out), dtype=np.complex64)
phase = np.angle(D[:, 0])
Dp = np.pad(D, [(0, 0), (0, 2)])
for j, s in enumerate(src_frames):
    i = int(np.floor(s)); f = s - i
    c0, c1 = Dp[:, i], Dp[:, i + 1]
    mag = (1 - f) * np.abs(c0) + f * np.abs(c1)
    out[:, j] = mag * np.exp(1j * phase)
    step = (src_frames[j + 1] - s) if j + 1 < n_out else 1.0       # source frames advanced per output hop
    dphi = np.angle(c1) - np.angle(c0) - phi_adv
    dphi = dphi - 2 * np.pi * np.round(dphi / (2 * np.pi))
    phase = phase + (phi_adv + dphi) * step
z = librosa.istft(out, hop_length=hop, length=len(y))
z = z / (np.max(np.abs(z)) + 1e-9) * np.max(np.abs(y))

tag = f"swing{r * 10:g}"
name = g["name"].replace("_full", f"_{tag}_full") if g["name"].endswith("_full") else f"{g['name']}_{tag}"
out_dir = Path(a.guide).parent
audio = out_dir / f"{name}_guide.flac"
sf.write(audio, np.stack([z, z], 1), sr)

mf = mido.MidiFile(g["score_midi"])
notes, on, t, tempo = [], {}, 0.0, 500000
for m in mido.merge_tracks(mf.tracks):
    if m.time:
        t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
    if m.type == "set_tempo":
        tempo = m.tempo
    elif m.type == "note_on" and m.velocity > 0:
        on[m.note] = t
    elif m.type in ("note_off", "note_on") and m.note in on:
        notes.append((on.pop(m.note), t, m.note))
notes.sort()
tpb, us = 480, int(round(60e6 / bpm))
ev = []
for s0, e0, p in notes:
    s1, e1 = float(warp(s0)), float(warp(e0))
    ev += [(s1, 1, p), (e1 - 1e-4, 0, p)]
ev.sort(key=lambda x: (x[0], x[1]))
mo = mido.MidiFile(ticks_per_beat=tpb)
tr = mido.MidiTrack(); mo.tracks.append(tr)
tr.append(mido.MetaMessage("set_tempo", tempo=us, time=0))
last = 0
for tm, kind, p in ev:
    tick = int(round(tm / beat * tpb))
    tr.append(mido.Message("note_on" if kind else "note_off", note=p, velocity=90 if kind else 0, time=max(0, tick - last)))
    last = max(last, tick)
smid = out_dir / f"{name}_score_sung.mid"
mo.save(smid)
meta = dict(g, name=name, audio=str(audio), score_midi=str(smid), retime={"kind": "swing", "ratio": r, "from": a.guide,
            "method": "phase vocoder, piecewise-linear beat-phase warp"})
(out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
# self-check: an off-beat eighth (phase 0.5) lands at `first` of the beat
print(json.dumps({"name": name, "ratio": r, "offbeat_phase_after": round(float(warp(0.5 * beat) / beat), 3),
                  "roundtrip_err_s": float(np.max(np.abs(unwarp(warp(np.linspace(0, 100, 9999))) - np.linspace(0, 100, 9999)))),
                  "notes": len(notes)}))
