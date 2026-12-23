"""Does the guide singer land on the written notes? (The Russian voice once took neighbours' pitches.) Median pYIN f0 of the middle
60 % of each sung note of the dry vocal against the score. Usage: note_pitch.py BUILD_DIR"""
import json, sys
from pathlib import Path
import librosa, numpy as np
B = Path(sys.argv[1]); S = json.loads((B / "logs/score.json").read_text()); P = json.loads((B / "openutau/vocal_vib.phonemes.json").read_text())["notes"]
y, sr = librosa.load(B / "audio/vocal_dry.wav", sr=16000); f, _, _ = librosa.pyin(y, fmin=130, fmax=1000, sr=sr, hop_length=160, frame_length=1024)
d = []
for v, q in zip(S["vocal"], P):
    if v["kind"] == "breath": continue
    a, b = q["note_ms"] / 10, q["note_end_ms"] / 10; s = f[int(a + .2 * (b - a)):int(a + .8 * (b - a)) + 1]; s = s[~np.isnan(s)]
    d.append((100 * (librosa.hz_to_midi(np.median(s)) - v["pitch"]) if len(s) else np.nan, v["syllable"], v["line"] + 1))
c = np.array([x[0] for x in d]); ok = ~np.isnan(c)
print(f"{B.name}: {ok.sum()} of {len(c)} notes voiced; within 50 c {np.mean(np.abs(c[ok]) < 50):.3f}; median |dev| {np.median(np.abs(c[ok])):.1f} c; off:", [(s, l, round(x)) for x, s, l in d if abs(x) >= 50], "unvoiced:", [(s, l) for x, s, l in d if np.isnan(x)])
