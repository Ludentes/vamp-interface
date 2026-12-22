"""CPU-only baseline: how much does pitch move inside notes? (guide-voice research 2026-12-21)
For each audio: vocal (dry file as-is, or harness separation cache if the file is a mix and the cache hit exists),
pyin f0 at 10 ms, split into voiced runs >= 300 ms ("held notes"), per run: detrended std in cents (in-note movement),
share of detrended spectral power in 4-8 Hz (vibrato band), and the peak 4-8 Hz modulation extent (cents).
Usage: python pitch_motion.py label=path [label=path ...]
"""
import sys, hashlib, pathlib, numpy as np, librosa
REPO = pathlib.Path("/home/newub/w/vamp-interface")
def vocal(p):
    p = pathlib.Path(p)
    if "vocal" in p.name:
        y, sr = librosa.load(p, sr=16000, mono=True); return y, "dry"
    key = hashlib.sha256(p.read_bytes()).hexdigest()
    for c in (REPO / "exp_output/music_eval/cache/sep").glob(f"{key}*.npz"):
        z = np.load(c); k = [x for x in z.files if "voc" in x.lower()][0]
        sr0 = 44100
        return librosa.resample(z[k].astype(np.float32), orig_sr=sr0, target_sr=16000), "sep-cache"
    return None, "no-cache"
def runs(f0, hop=0.01, min_s=0.3):
    v = ~np.isnan(f0); out=[]; i=0
    while i < len(f0):
        if v[i]:
            j=i
            while j < len(f0) and v[j]: j+=1
            if (j-i)*hop >= min_s: out.append((i,j))
            i=j
        else: i+=1
    return out
for arg in sys.argv[1:]:
    lab, path = arg.split("=",1)
    y, how = vocal(path)
    if y is None: print(lab, how); continue
    f0, vf, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    f0 = np.where(vp >= 0.5, f0, np.nan)
    stds=[]; vib=[]; ext=[]
    for a,b in runs(f0):
        c = 1200*np.log2(f0[a:b]); seg = c[10:-5] if b-a > 40 else c  # skip onset 100 ms
        if len(seg) < 20: continue
        t = np.arange(len(seg)); d = seg - np.polyval(np.polyfit(t, seg, 1), t)
        stds.append(d.std())
        P = np.abs(np.fft.rfft(d*np.hanning(len(d))))**2; fr = np.fft.rfftfreq(len(d), 0.01)
        band = (fr>=4)&(fr<=8); vib.append(P[band].sum()/max(P[fr>0.5].sum(),1e-9))
        ext.append(2*np.sqrt(2)*np.sqrt(P[band].sum()/ (np.hanning(len(d))**2).sum()/len(d)*2) if band.any() else 0)
    s=np.array(stds); v=np.array(vib)
    print(f"{lab:28s} {how:9s} runs={len(s):4d} in-note std cents med={np.median(s):5.1f} p90={np.percentile(s,90):5.1f} "
          f"vib-band share med={np.median(v):.2f} share>0.5: {np.mean(v>0.5):.2f}")
