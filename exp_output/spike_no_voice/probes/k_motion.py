"""Falsifier for idea 1 (adversarial review): does the flat line ride the codes? In-note pitch motion (pitch_motion.py's
metric: detrended std in cents over voiced runs >= 300 ms, 4-8 Hz vibrato share) on existing covers of the FLAT
Awata guide at K=0 (codes only), K=1, K=2, K=3, plus the guide vocal itself. Separation via the harness's
scripts.music_eval.audio.separate (cached; computed if missing). Usage (harness env, repo root):
  python k_motion.py OUT.txt label=path ...    (a path containing 'vocal' is read as a dry vocal)"""
import sys
from pathlib import Path
import numpy as np, librosa
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_eval.audio import SR, separate  # noqa: E402

def runs(f0, hop=0.01, min_s=0.3):
    v = ~np.isnan(f0); out = []; i = 0
    while i < len(f0):
        if v[i]:
            j = i
            while j < len(f0) and v[j]: j += 1
            if (j - i) * hop >= min_s: out.append((i, j))
            i = j
        else: i += 1
    return out

out = open(sys.argv[1], "a")
for arg in sys.argv[2:]:
    lab, path = arg.split("=", 1)
    if "vocal" in Path(path).name:
        y, _ = librosa.load(path, sr=16000, mono=True)
    else:
        v, _ = separate(path); y = librosa.resample(v.astype(np.float32), orig_sr=SR, target_sr=16000)
    f0, vf, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    f0 = np.where(vp >= 0.5, f0, np.nan)
    stds, vib = [], []
    for a, b in runs(f0):
        c = 1200 * np.log2(f0[a:b]); seg = c[10:-5] if b - a > 40 else c
        if len(seg) < 20: continue
        t = np.arange(len(seg)); d = seg - np.polyval(np.polyfit(t, seg, 1), t)
        stds.append(d.std())
        P = np.abs(np.fft.rfft(d * np.hanning(len(d)))) ** 2; fr = np.fft.rfftfreq(len(d), 0.01)
        vib.append(P[(fr >= 4) & (fr <= 8)].sum() / max(P[fr > 0.5].sum(), 1e-9))
    s, vv = np.array(stds), np.array(vib)
    line = (f"{lab:44s} runs={len(s):4d} in-note std cents med={np.median(s):5.1f} p90={np.percentile(s, 90):5.1f} "
            f"vib-band share>0.5: {np.mean(vv > 0.5):.2f}")
    print(line, flush=True); out.write(line + "\n"); out.flush()
