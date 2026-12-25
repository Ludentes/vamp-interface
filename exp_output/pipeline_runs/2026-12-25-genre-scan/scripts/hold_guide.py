"""Guide H = guide V plus plain held chords: no rhythm, no genre, so pauses are not silent and the harmony is given.
Soft additive organ tone, C3-B3 (under the vocal), one chord per written chord, 11 dB under the voice.
Usage (repo root): .venv-music/bin/python .../hold_guide.py"""
import json, shutil
from pathlib import Path
import mido, numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; V = "scan_v_acc-none_full"; H = "scan_h_full"
g = json.loads((R / f"guides/{V}.json").read_text()); v, sr = sf.read(g["audio"], always_2d=True); v = v.mean(1)
t = 0; first = None
for m in mido.MidiFile(g["score_midi"]):
    t += m.time
    if first is None and m.type == "note_on" and m.velocity: first = t
bar = 4 * 60 / g["bpm"]; PC = {"C": (0, 4, 7), "Am": (9, 0, 4), "F": (5, 9, 0), "G": (7, 11, 2), "G7": (7, 11, 5)}
CH = "C|Am|F|G|C|Am|F G7|C|C|G|Am|F|F|G|F G7|C".split("|")
ev = [(first - bar * k, bar, "C") for k in (2, 1)]                 # the two empty bars before the voice
for i, b in enumerate(CH):
    c = b.split(); ev += [(first + bar * (i + k / len(c)), bar / len(c), x) for k, x in enumerate(c)]
ev.append((first + bar * 16, len(v) / sr - (first + bar * 16) + .1, "C"))
pad = np.zeros(len(v) + sr)
for on, d, c in ev:
    a, n = max(0, int(on * sr)), int((d + .06) * sr); x = np.arange(n) / sr; s = np.zeros(n)
    for pc in PC[c]:
        f = 440 * 2 ** ((48 + pc - 69) / 12); s += sum(np.sin(2 * np.pi * f * k * x + k) / k ** 1.6 for k in range(1, 6))
    e = np.minimum(1, np.minimum(x / .06, x[::-1] / .06)); s = (s * e)[:len(pad) - a]; pad[a:a + len(s)] += s
pad = pad[:len(v)]; f = int(.8 * sr); pad[-f:] *= np.linspace(1, 0, f)
act = np.abs(v) > .02 * np.abs(v).max(); rms = lambda y: np.sqrt((y ** 2).mean())
pad *= rms(v[act]) / rms(pad) * 10 ** (-11 / 20); y = v + pad; y *= .89 / np.abs(y).max()
out = R / f"guides/{H}_guide.flac"; sf.write(out, y, sr, subtype="PCM_24")
g.update(name=H, base=V, kind="voice + held chords, -11 dB", audio=str(out)); (R / f"guides/{H}.json").write_text(json.dumps(g, indent=1))
print("first note", round(first, 2), "seconds", g["seconds"], "audio", round(len(v) / sr, 2), "bars", bar)
