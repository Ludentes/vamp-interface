"""Is the voice of the open-endings build the same singing as the original outside the changed notes?
Usage: python open_endings_voice.py BUILDS_DIR BASE    Prints, per sung line, waveform correlation, level and median pitch."""
import json, sys
import numpy as np, soundfile as sf, librosa
R, base = sys.argv[1:3]
(a, sr), (b, _) = (sf.read(f"{R}/{n}/audio/vocal_dry.wav", always_2d=True) for n in (base, base + "_open"))
a, b = a.mean(1), b.mean(1); print("seconds", len(a) / sr, len(b) / sr)
va, vb = (json.load(open(f"{R}/{n}/logs/score.json")) for n in (base, base + "_open"))
q = 60 / va["bpm"]; notes = [v for v in va["vocal"] if v["kind"] != "breath"]; nb = [v for v in vb["vocal"] if v["kind"] != "breath"]
groups, cur = [], [0]
for i in range(1, len(notes)):
    if notes[i]["onset_q"] - notes[i-1]["onset_q"] - notes[i-1]["dur_q"] > .4: groups.append(cur); cur = []
    cur.append(i)
groups.append(cur)
def f0(x):
    f, v, _ = librosa.pyin(librosa.resample(x, orig_sr=sr, target_sr=16000), fmin=150, fmax=900, sr=16000); return np.nanmedian(librosa.hz_to_midi(f)) if v.any() else np.nan
for g in groups:
    s, e = int((notes[g[0]]["onset_q"] * q - .15) * sr), int(((notes[g[-1]]["onset_q"] + notes[g[-1]]["dur_q"]) * q + .15) * sr)
    x, y = a[s:e], b[s:e]; n = min(len(x), len(y)); x, y = x[:n], y[:n]
    last = slice(int((notes[g[-1]]["onset_q"] * q + .08) * sr), int((notes[g[-1]]["onset_q"] + notes[g[-1]]["dur_q"]) * q * sr))
    ch = [i for i in g if notes[i]["pitch"] != nb[i]["pitch"]]
    print(f"{s/sr:6.2f}-{e/sr:6.2f} {notes[g[0]]['syllable']:>6}..{notes[g[-1]]['syllable']:<6} corr {np.corrcoef(x, y)[0,1]:.3f} rms diff/voice {np.std(x-y)/np.std(x):.2f} changed {[(notes[i]['syllable'],notes[i]['pitch'],nb[i]['pitch']) for i in ch]}"
          + (f" last note heard {f0(a[last]):.2f} -> {f0(b[last]):.2f}" if ch else ""))
