"""f0-following voiceless carrier (adversarial review fix): a vowel-like harmonic tone that follows A0's OWN extracted
f0 contour (pexp60fixvib: glides, drift, vibrato) and A0's loudness envelope, so a carrier guide differs from A0's
guide in timbre only, not in pitch motion or syllable rhythm.

- f0: librosa pyin on A0's dry vocal stem (16 kHz, 10 ms hop, 65-1100 Hz, voiced prob >= 0.5); unvoiced gaps up to
  60 ms bridged by linear interpolation in cents, so glides stay continuous; longer gaps (consonants, rests) silent.
- envelope: frame RMS (40 ms window, 10 ms hop) of the same stem, so the carrier dips where A0's consonants are and
  keeps its syllable rhythm (the "syllable-gated" carrier of the review).
- timbre: additive harmonics with a -6 dB/oct source through fixed neutral /a/-like formants (F1 750, F2 1200,
  F3 2600 Hz), no breath noise; one fixed spectrum, i.e. a voice-like but clearly non-human buzz.

Writes OUT/a0_f0.npz (f0 Hz per 10 ms on the guide timeline, envelope, voiced mask) and the carrier lead WAV on the GUIDE
timeline, ready for make_voice_guides.py guidefile=... . Usage: python make_f0_carrier.py OUT_WAV
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]
A0 = json.loads((REPO / "exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib.json").read_text())
SR, HOP = 48000, 0.01


def main():
    out_wav = Path(sys.argv[1])
    t_from, total = A0["shift_s"], int(round(A0["seconds"] * SR))
    y, _ = librosa.load(A0["vocal_stem"], sr=16000, mono=True)
    y = y[int(round(t_from * 16000)):]
    y = np.pad(y, (0, max(0, int(A0["seconds"] * 16000) - len(y))))[: int(A0["seconds"] * 16000)]
    cache = ARCH / "results/a0_f0.npz"
    if cache.exists():
        z = np.load(cache); f0, vp = z["f0"], z["vp"]
    else:
        f0, _, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=y, frame_length=640, hop_length=160, center=True)[0][: len(f0)]
    voiced = (vp >= 0.5) & ~np.isnan(f0)
    cents = np.where(voiced, 1200 * np.log2(np.where(voiced, f0, 1.0) / 440.0), np.nan)
    # bridge short unvoiced gaps (<= 60 ms) between voiced frames
    idx = np.flatnonzero(voiced)
    fill = voiced.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= 7:
            cents[a:b + 1] = np.linspace(cents[a], cents[b], b - a + 1)
            fill[a:b + 1] = True
    np.savez(cache, f0=f0, vp=vp, rms=rms, fill=fill, cents=cents)
    # per-sample f0 and amplitude
    tf = np.arange(len(cents)) * HOP
    ts = np.arange(total) / SR
    c_s = np.interp(ts, tf, np.nan_to_num(cents, nan=0.0))
    on_s = np.interp(ts, tf, fill.astype(float)) > 0.5
    env = np.interp(ts, tf, rms / (rms.max() + 1e-9))
    # 5 ms fades at voicing edges
    g = np.convolve(on_s.astype(float), np.ones(240) / 240, mode="same")
    amp = env * g
    f = np.where(on_s, 440.0 * 2 ** (c_s / 1200), 0.0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    lead = np.zeros(total)
    fmin = f[f > 0].min()
    for k in range(1, int(8000 / fmin) + 1):
        fk = k * f
        ok = (fk > 0) & (fk < 8000)
        gain = np.zeros(total)
        gain[ok] = sum(a / np.sqrt(1 + ((fk[ok] - fc) / (bw / 2)) ** 2)
                       for fc, bw, a in ((750, 130, 1.0), (1200, 160, 0.6), (2600, 250, 0.25))) / k
        lead += gain * np.sin(k * phase)
    lead *= amp
    lead /= np.max(np.abs(lead)) + 1e-9
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, lead.astype(np.float32), SR)
    print(json.dumps({"voiced_frames": int(voiced.sum()), "bridged_frames": int(fill.sum() - voiced.sum()),
                      "seconds": total / SR, "out": str(out_wav)}))


if __name__ == "__main__":
    main()
