"""Voice + plain held chords, 11 dB under the voice (the genre scan's hold_guide.py, with chords and start time read from the draft).
Usage: hold_guide.py NAME"""
import json, sys
from pathlib import Path
import mido, numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parents[2])); n = sys.argv[1]
from scripts.music_spec.spec import load_draft
sp = load_draft(str(R / f"drafts/{n}.abc")); g = json.loads((R / f"guides/{n}_v_acc-none_full.json").read_text())
v, sr = sf.read(g["audio"], always_2d=True); v = v.mean(1); t = 0; first = None
for m in mido.MidiFile(g["score_midi"]):
    t += m.time
    if first is None and m.type == "note_on" and m.velocity: first = t
q = 60 / g["bpm"]; t0 = first - min(x.onset for x in sp.notes) * q; end = sp.bars[-1][0] + sp.bars[-1][1]
cs = [(t0 + c.time * q, (nx - c.time) * q, sorted(c.pcs)) for c, nx in zip(sp.chords, [c.time for c in sp.chords[1:]] + [end])]
lead = cs[0]; cs = [(0, lead[0], lead[2])] + cs + [(t0 + end * q, max(.1, len(v) / sr - t0 - end * q), cs[-1][2])]
pad = np.zeros(len(v) + sr)
for on, d, pcs in cs:
    if d <= .05: continue
    a, k = max(0, int(on * sr)), int((d + .06) * sr); x = np.arange(k) / sr; s = np.zeros(k)
    for pc in pcs:
        f = 440 * 2 ** ((48 + pc - 69) / 12); s += sum(np.sin(2 * np.pi * f * j * x + j) / j ** 1.6 for j in range(1, 6))
    e = np.minimum(1, np.minimum(x / .06, x[::-1] / .06)); s = (s * e)[:len(pad) - a]; pad[a:a + len(s)] += s
pad = pad[:len(v)]; f = int(.8 * sr); pad[-f:] *= np.linspace(1, 0, f)
act = np.abs(v) > .02 * np.abs(v).max(); rms = lambda y: np.sqrt((y ** 2).mean())
pad *= rms(v[act]) / rms(pad) * 10 ** (-11 / 20); y = v + pad; y *= .89 / np.abs(y).max()
out = R / f"guides/{n}_h_guide.flac"; sf.write(out, y, sr, subtype="PCM_24")
g.update(name=f"{n}_h", base=f"{n}_v", kind="voice + held chords, -11 dB", audio=str(out)); (R / f"guides/{n}_h.json").write_text(json.dumps(g, indent=1))
print(n, "first note", round(first, 2), "score start", round(t0, 2), "seconds", g["seconds"], "audio", round(len(v) / sr, 2), "key", g["keyscale"])
