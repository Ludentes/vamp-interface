"""Hard or soft «л» before the vowel of «флеш-»? A soft consonant pulls the second formant (F2) up at the vowel's start, a hard
one down. F2 by LPC on the separated vocal, 20-90 ms after the written vowel onset region, against F2 in the vowel's middle.
Usage: hard_l.py SCORE_BUILD label=VOCAL ...   prints, per «флеш» note, F2 start / middle in Hz."""
import json, sys, numpy as np, librosa, mido
from pathlib import Path
from scipy.signal import lfilter
def f2(x, sr):
    x = lfilter([1, -.97], 1, x) * np.hamming(len(x)); a = librosa.lpc(x, order=12); r = np.roots(a); r = r[np.imag(r) > 0]
    f = np.angle(r) * sr / 2 / np.pi; bw = -np.log(np.abs(r)) * sr / np.pi; f = sorted(f[(bw < 500) & (f > 250)])
    c = [q for q in f if 1000 < q < 2800]; return c[0] if c else np.nan
b = Path(sys.argv[1]); d = json.load(open(b / "openutau/vocal_vib.phonemes.json")); notes = d["notes"]
notes = [n for n in notes if str(n.get("lyric") or n.get("Lyric")).split("[")[0] not in ("AP", "SP", "br", "breath")]   # breaths are not in the score
idx = [i for i, n in enumerate(notes) if "фле" in str(n.get("lyric") or n.get("Lyric"))]
t = 0; on = []
for m in mido.MidiFile(sys.argv[2]):
    t += m.time
    if m.type == "note_on" and m.velocity: on.append(t)
assert len(on) == len(notes), (len(on), len(notes))
for a in sys.argv[3:]:
    lab, p = a.split("=", 1); y, sr = librosa.load(p, sr=11025); out = []
    for i in idx:
        T = on[i]; w = lambda s, e: np.nanmedian([f2(y[int(q * sr):int((q + .03) * sr)], sr) for q in np.arange(T + s, T + e, .008)])
        out.append(f"{w(-.01, .05):.0f}/{w(.10, .17):.0f}")
    print(lab, "start/middle", *out)
