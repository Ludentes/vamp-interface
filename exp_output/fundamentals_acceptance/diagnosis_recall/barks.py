"""Vocal bursts where the score has a rest ("barks"): separated-vocal 20 ms RMS above -20 dB of the take's sung median, in
score rests >= 0.25 s (edges trimmed 0.12 s), lasting >= 60 ms. Usage: python -I barks.py SCORE_SUNG.mid VOCAL..."""
import sys, numpy as np, soundfile as sf, mido
t = 0; on = {}; notes = []
for m in mido.MidiFile(sys.argv[1]):
    t += m.time
    if m.type == "note_on" and m.velocity: on[m.note] = t
    elif m.type in ("note_on", "note_off") and m.note in on: notes.append((on.pop(m.note), t))
notes.sort(); rests = [(a[1], b[0]) for a, b in zip(notes, notes[1:]) if b[0] - a[1] >= .25] + [(notes[-1][1], notes[-1][1] + 4)]
rests = [(0, notes[0][0])] + rests
print("rests", [(round(a, 2), round(b, 2)) for a, b in rests])
for p in sys.argv[2:]:
    x, sr = sf.read(p, always_2d=True); x = x.mean(1); h = int(.02 * sr); n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[:n*h].reshape(n, h) ** 2).mean(1)) + 1e-9); tt = np.arange(n) * .02
    sung = np.zeros(n, bool)
    for a, b in notes: sung |= (tt >= a) & (tt < b)
    ref = np.median(db[sung]); out = []
    for a, b in rests:
        idx = np.where((tt >= a + .12) & (tt < b - .12))[0]; run = []
        for i in list(idx) + [-1]:
            if i >= 0 and db[i] > ref - 20 and (not run or i == run[-1] + 1): run.append(i); continue
            if len(run) >= 3: out.append(f"{run[0]*.02:.2f}-{run[-1]*.02+.02:.2f} ({db[run].max()-ref:+.0f})")
            run = [i] if i >= 0 and db[i] > ref - 20 else []
    print("/".join(p.split("/")[-2:]), len(out), "; ".join(out))
