"""Scratch (spike_thin_band): swing measure on a (separated or dry) vocal. Pre-registered, not tuned.
Grid: beats every 60/bpm s from the audio start (all guides/covers share the guide's time origin; the guide starts on a
bar), shifted by a lag L in [-0.15, 0.15] s fitted as the shift that maximises the summed onset strength at the beats.
Onset strength: librosa mel-flux, hop 256 at 22.05 kHz. Peak rule as scripts' swing_probe: per beat interval the
strongest onset peak at phase 0.3-0.8, kept when it rises 2 x MAD above the interval median.
PRIMARY ratio = median phase p, ratio p/(1-p)  (straight 1.0, triplet swing 2.0).
PAIRED (secondary) = only intervals that also have an on-beat onset (peak above the same threshold within +-0.15 of the
interval start AND of the next start); p = (t_off - t_on)/(t_on_next - t_on); ratio p/(1-p).
Usage: python swing_vocal.py BPM OUT.json label=AUDIO ..."""
import json, sys
import librosa, numpy as np
SR, HOP, K = 22050, 256, 2.0
FPS = SR / HOP
def measure(path, bpm):
    y, _ = librosa.load(path, sr=SR, mono=True)
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP); e = e / (e.max() + 1e-9)
    P = 60.0 / bpm; mad = np.median(np.abs(e - np.median(e))) + 1e-9; dur = len(e) / FPS
    def at(t): return e[min(len(e) - 1, max(0, int(round(t * FPS))))]
    lags = np.arange(-0.15, 0.1501, 0.005)
    sc = [sum(at(k * P + L) for k in range(int(dur / P) - 1)) for L in lags]
    L = float(lags[int(np.argmax(sc))])
    ph, ph2 = [], []
    n_int = int(dur / P) - 2
    def peak(i0, i1, lo, hi):
        seg = e[i0:i1]; n = len(seg); a, b = int(lo * n), max(int(lo * n) + 1, int(hi * n))
        if n < 8: return None, None
        j = a + int(np.argmax(seg[a:b]))
        return (j, seg[j] - np.median(seg) > K * mad) if True else None
    for k in range(n_int):
        t0 = k * P + L; t1 = t0 + P
        if t0 < 0: continue
        i0, i1 = int(t0 * FPS), int(t1 * FPS)
        if i1 - i0 < 8 or i1 > len(e): continue
        seg = e[i0:i1]; n = len(seg); lo, hi = int(0.3 * n), int(0.8 * n)
        j = lo + int(np.argmax(seg[lo:hi]))
        if seg[j] - np.median(seg) > K * mad:
            ph.append(j / n)
            # paired: on-beat onsets at both ends
            w = int(0.15 * n)
            def onb(c):
                a, b = max(0, c - w), min(len(e), c + w + 1)
                m = a + int(np.argmax(e[a:b])); return m if e[m] - np.median(seg) > K * mad else None
            a_on, b_on = onb(i0), onb(i1)
            if a_on is not None and b_on is not None and b_on > a_on + 8:
                ph2.append((i0 + j - a_on) / (b_on - a_on))
    out = {"lag_s": round(L, 3), "n": len(ph), "n_paired": len(ph2)}
    for key, p in (("ratio", ph), ("ratio_paired", ph2)):
        if p:
            m = float(np.median(p)); out[key] = round(m / (1 - m), 3); out["phase" if key == "ratio" else "phase_paired"] = round(m, 3)
        else:
            out[key] = None
    return out
if __name__ == "__main__":
    bpm, outp = float(sys.argv[1]), sys.argv[2]; res = {}
    for a in sys.argv[3:]:
        lab, path = a.split("=", 1); res[lab] = measure(path, bpm); print(lab, res[lab], flush=True)
    json.dump(res, open(outp, "w"), indent=1)
