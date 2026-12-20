"""Where does the "metallic" sound come from, and how wet is the mix? Measures, per audio file, on the frames
where the dry vocal is voiced (pYIN on the dry render):

- hf_hnr_db: harmonic-to-inharmonic energy in 4-8 kHz (energy within +-15% of f0 around each harmonic vs the
  rest). A buzzy/metallic vocoder voice is too harmonic up high; natural voices have aspiration noise there.
- hf_ratio_db: 4-8 kHz energy relative to 0.3-4 kHz.
- flatness_4_8k: spectral flatness in 4-8 kHz (low = tonal/peaky).
- peak_ringing_db: long-term spectrum 2-8 kHz, max of (spectrum - its 1/3-octave smoothed version): narrow
  fixed resonances (comb-filter ringing, e.g. Freeverb) show up as tall peaks.
- tail_db: energy in the 300 ms after each sung phrase end relative to the 300 ms before it (reverb/echo).

    bash exp_output/music_symbolic/probes/uvrun.sh python timbre.py OUT.json DRY.wav [LABEL=FILE ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np


def load(path, sr=44100):
    import librosa
    import soundfile as sf
    y, s = sf.read(path, always_2d=True, dtype="float32")
    y = y.mean(1)
    return librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y


def f0_track(y, sr, hop):
    import librosa
    f0, vflag, _ = librosa.pyin(y, fmin=70, fmax=1100, sr=sr, frame_length=4096, hop_length=hop)
    return np.where(vflag, f0, np.nan)


def analyse(y, f0, sr=44100, n_fft=4096, hop=1024):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    n = min(S.shape[1], len(f0))
    S, f0 = S[:, :n], f0[:n]
    tot = S.sum(0)
    keep = ~np.isnan(f0) & (tot > np.percentile(tot, 30))
    hf = (freqs >= 4000) & (freqs < 8000)
    lf = (freqs >= 300) & (freqs < 4000)
    hnr = []
    for t in np.where(keep)[0]:
        h = freqs[hf] / f0[t]
        dist = np.abs(h - np.round(h))
        on = dist < 0.15
        e_on, e_off = S[hf, t][on].sum(), S[hf, t][~on].sum()
        # normalise by bin counts (on-harmonic bins are ~30% of the band)
        if on.sum() and (~on).sum():
            hnr.append(10 * np.log10((e_on / on.sum() + 1e-15) / (e_off / (~on).sum() + 1e-15)))
    Sk = S[:, keep]
    ratio = 10 * np.log10((Sk[hf].sum(0) + 1e-15) / (Sk[lf].sum(0) + 1e-15))
    flat = np.exp(np.mean(np.log(Sk[hf] + 1e-15), 0)) / (np.mean(Sk[hf], 0) + 1e-15)
    ltas = 10 * np.log10(S[:, keep].mean(1) + 1e-15)
    band = (freqs >= 2000) & (freqs < 8000)
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(ltas, size=25)   # ~270 Hz at 10.8 Hz/bin
    ring = float(np.max((ltas - sm)[band]))
    return {"hf_hnr_db": round(float(np.median(hnr)), 2), "hf_ratio_db": round(float(np.median(ratio)), 2),
            "flatness_4_8k": round(float(np.median(flat)), 4), "peak_ringing_db": round(ring, 2),
            "voiced_frames": int(keep.sum())}


def tail_db(y, f0, sr=44100, hop=1024):
    """Phrase ends: voiced runs (>=0.5 s) followed by >=0.4 s unvoiced in the dry; energy after/before."""
    v = ~np.isnan(f0)
    ends = []
    run = 0
    for i in range(len(v) - 1):
        run = run + 1 if v[i] else 0
        if v[i] and not v[i + 1] and run * hop / sr >= 0.5:
            nxt = v[i + 1:i + 1 + int(0.4 * sr / hop)]
            if not nxt.any():
                ends.append((i + 1) * hop)
    w = int(0.3 * sr)
    vals = []
    for e in ends:
        if e - w < 0 or e + w + int(0.05 * sr) > len(y):
            continue
        before = np.mean(y[e - w:e] ** 2)
        after = np.mean(y[e + int(0.05 * sr):e + int(0.05 * sr) + w] ** 2)
        vals.append(10 * np.log10((after + 1e-15) / (before + 1e-15)))
    return round(float(np.median(vals)), 2) if vals else None, len(vals)


def main():
    out = sys.argv[1]
    dry = load(sys.argv[2])
    f0 = f0_track(dry, 44100, 1024)
    res = {}
    for arg in [f"dry={sys.argv[2]}"] + sys.argv[3:]:
        label, path = arg.split("=", 1)
        y = load(path)
        n = min(len(y), len(dry))
        r = analyse(y[:n], f0)
        r["tail_db"], r["tail_n"] = tail_db(y[:n], f0)
        r["file"] = path
        res[label] = r
        print(label, {k: v for k, v in r.items() if k != "file"}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
