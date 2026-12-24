"""How much do held notes shake? Per score note >= 0.4 s: slow trend (2nd order) removed from pitch (cents) and loudness (dB), then the
strength (rms) between LO and HI Hz: 3-8 = vibrato speed, 8-20 = flutter. Median over the notes. Loudness is that of the separated voice.
Usage (repo root, PYTHONPATH=.): uvrun.sh python tremble.py SCORE.mid LABEL=AUDIO ...   ("dry" in the label: a voice file, not separated)"""
import sys
import numpy as np
from scripts.music_eval import audio as A, pitch as P
notes = [n for n in P.read_midi_notes(sys.argv[1]) if n[1] - n[0] >= 0.4]
def band(x, lo, hi):
    t = np.linspace(-1, 1, len(x)); d = x - np.polyval(np.polyfit(t, x, 2), t); w = np.hanning(len(d)); F = np.abs(np.fft.rfft(d * w)) ** 2
    f = np.fft.rfftfreq(len(d), .01); return np.sqrt(2 * F[(f >= lo) & (f < hi)].sum() / len(d) / (w ** 2).sum())
print(f"{len(notes)} held notes\n| voice | pitch 3-8 Hz, cents | pitch 8-20 Hz | loudness 3-8 Hz, dB | loudness 8-20 Hz | notes read |\n|---|---|---|---|---|---|")
for a in sys.argv[2:]:
    lab, p = a.split("=", 1); v = A.load(p) if "dry" in lab else A.separate(p)[0]; f0, _ = P.f0_track(v, A.SR); db = A.frame_db(v, win_s=.025); r = []
    for s, e, _m in notes:
        i, j = int((s + .08) / .01), int((e - .06) / .01); c = f0[i:j]
        if len(c) < 25 or np.isnan(c).mean() > .1: continue
        c = 1200 * np.log2(np.interp(np.arange(len(c)), np.flatnonzero(~np.isnan(c)), c[~np.isnan(c)])); c = np.clip(c, np.median(c) - 150, np.median(c) + 150); l = db[i:j]
        r.append([band(c, 3, 8), band(c, 8, 20), band(l, 3, 8), band(l, 8, 20)])
    m = np.median(np.array(r), 0); print(f"| {lab} | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.2f} | {m[3]:.2f} | {len(r)} |", flush=True)
