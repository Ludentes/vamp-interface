"""Per 200 ms window (one ACE code), how loud the guide's band is against its voice, rebuilt exactly as
scripts/music_symbolic/guide.py mixes it (norm(norm(v) + 0.5*norm(piano) + drums)). Reports, over sung windows:
median voice-minus-band level (dB), share of sung windows where the band is louder, and the same in the speech
formant band 300-3400 Hz, the consonant band 3-8 kHz (all band, and the kit alone). Usage: python band_vs_voice.py GUIDE_JSON [...]"""
import json, sys
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.music_symbolic import guide as G

def norm(x): return x / (np.max(np.abs(x)) + 1e-9)

def band(x, lo, hi):
    S = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / G.SR); S[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(S, len(x))

for p in sys.argv[1:]:
    m = json.load(open(p)); b = Path(m["build"]); t0 = float(m["shift_s"]); total = int(float(m["seconds"]) * G.SR)
    score = json.loads((b / "logs/score.json").read_text())
    notes = G.sung_notes(G.midi_notes(b / "midi/vocal_plain.mid"), score)   # as guide.py main
    v, _ = librosa.load(m["vocal_stem"], sr=G.SR, mono=True); v = np.pad(v[int(t0 * G.SR):][:total], (0, max(0, total - len(v[int(t0 * G.SR):][:total]))))
    acc = G.build_piano(b, t0, total)
    d = G.electro_drums(score, notes, v, t0, total) if score.get("drums") else np.zeros(total)
    voice = norm(v); bandsig = 0.5 * norm(acc) + d / (np.max(np.abs(v)) + 1e-9) * 0.89
    for lab, (vv, bb) in {"full": (voice, bandsig), "300-3400Hz": (band(voice, 300, 3400), band(bandsig, 300, 3400)),
                       "3-8kHz": (band(voice, 3000, 8000), band(bandsig, 3000, 8000)),
                       "drums 3-8kHz": (band(voice, 3000, 8000), band(d / (np.max(np.abs(v)) + 1e-9) * 0.89 + 0 * voice, 3000, 8000))}.items():
        W = int(0.2 * G.SR); n = total // W
        ev = np.array([np.sqrt(np.mean(vv[i*W:(i+1)*W] ** 2)) for i in range(n)])
        eb = np.array([np.sqrt(np.mean(bb[i*W:(i+1)*W] ** 2)) for i in range(n)])
        sung = ev > 0.1 * np.max(ev)
        snr = 20 * np.log10((ev[sung] + 1e-9) / (eb[sung] + 1e-9))
        print(f"{Path(p).stem[:45]:45s} {lab:11s} sung windows {sung.sum():3d}  voice-band median {np.median(snr):+5.1f} dB  "
              f"p10 {np.percentile(snr,10):+5.1f}  band louder in {np.mean(snr<0):.0%}")
