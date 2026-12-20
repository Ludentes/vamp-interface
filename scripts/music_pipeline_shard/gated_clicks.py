"""Click count split into all events vs events inside audible passages (50 ms before the event within 20 dB of the
file RMS). The plain detector (analyze_audio.clicks) also fires on onsets after silence, which inflates counts for dry vocals.
Usage: uv run --with soundfile --with numpy --with scipy --with pyloudnorm python -I gated_clicks.py <scripts_dir> <ab_dir>
"""
import sys, glob, json, numpy as np, soundfile as sf
sys.path.insert(0, sys.argv[1]); from analyze_audio import clicks
ab = sys.argv[2]; out = {}
def gated(path):
    x, sr = sf.read(path, always_2d=True); m = x.mean(1)
    ev = clicks(m, sr); w = int(0.05 * sr)
    rms = lambda t: np.sqrt(np.mean(m[max(0, int(t*sr) - w): int(t*sr)] ** 2) + 1e-12)   # 50 ms BEFORE the event
    ref = np.sqrt(np.mean(m ** 2)) + 1e-12
    keep = [t for t in ev if 20 * np.log10(rms(t) / ref) > -20]   # preceded by audible signal: not an onset after silence
    return len(ev), len(keep)
for l in ("en", "ru"):
    inp = json.load(open(f"{ab}/{l}/inputs.json"))
    for k, p in inp.items(): out[f"{l} INPUT:{k}"] = gated(p)
    for f in sorted(glob.glob(f"{ab}/{l}/rvc/*.flac")): out[f"{l} {f.split('/')[-1][:-len('_00001.flac')]}"] = gated(f)
for k, (a, b) in out.items(): print(f"{k:24} all={a:3} in_signal={b:3}")
json.dump(out, open(f"{ab}/gated_clicks.json", "w"), indent=1)
