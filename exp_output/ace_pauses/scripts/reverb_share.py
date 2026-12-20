"""Reverb share over time from the de-reverb model (control f): per 10 s window, energy of (separated wet vocal minus
the anvuew noreverb vocal) over the wet vocal's energy, in dB, for windows where the vocal is within 30 dB of its
p99. Higher = more of the vocal is reverb (as the model sees it). Input: audio/dereverb/<tag>/ from dereverb_remix.py.
Writes results/reverb_share.md. Run: exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/reverb_share.py"""
from pathlib import Path
import numpy as np, soundfile as sf
A = Path(__file__).resolve().parents[1]
out = []
for d in sorted((A / "audio/dereverb").iterdir()):
    wet = next(d.glob("*_(vocals)_vocals_mel_band_roformer.flac"))
    dry = next(d.glob("*(noreverb)*.flac"))
    w, sr = sf.read(wet, always_2d=True); r, _ = sf.read(dry, always_2d=True)
    n = min(len(w), len(r)); w, r = w[:n].mean(1), r[:n].mean(1)
    lvl = 10 * np.log10(np.convolve(w ** 2, np.ones(882) / 882, "same") + 1e-12)
    act = lvl > np.percentile(lvl[::441], 99) - 30
    rows, total = [], []
    for t0 in range(0, int(n / sr), 10):
        s = slice(t0 * sr, (t0 + 10) * sr)
        a = act[s]
        if a.mean() < 0.2:
            rows.append(f"{t0}-{t0+10}: -"); continue
        e = np.sum(((w[s] - r[s]) * a) ** 2) / np.sum((w[s] * a) ** 2)
        rows.append(f"{t0}-{t0+10}: {10*np.log10(e):.1f}")
        total.append(e)
    out.append(f"| {d.name} | {10*np.log10(np.mean(total)):.1f} | " + " · ".join(rows) + " |")
txt = "| render | reverb share dB (whole) | per 10 s window: reverb share dB |\n|---|---|---|\n" + "\n".join(out) + "\n"
(A / "results/reverb_share.md").write_text(txt); print(txt)
