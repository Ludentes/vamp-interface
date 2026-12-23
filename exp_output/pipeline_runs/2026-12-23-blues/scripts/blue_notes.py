"""Are the written blue notes sung as written? E major blues: G natural (blue third) and D natural (seventh), against the
major-scale neighbours G# and D#. For each written note, the median f0 of the separated vocal over the note's middle 60 %,
as cents from the written pitch, octave folded. Controls: written G#, E, A, B notes.
Audio must start with the score (covers do; builds/*/audio/vocal_dry.wav does not).
Usage: blue_notes.py SCORE.mid label=AUDIO ..."""
import sys, numpy as np, librosa, mido
from concurrent.futures import ProcessPoolExecutor
def notes(p):
    t, on, out = 0, {}, []
    for m in mido.MidiFile(p):
        t += m.time
        if m.type == "note_on" and m.velocity: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: out.append((on.pop(m.note), t, m.note))
    return out
def one(arg):
    lab, p = arg.split("=", 1); y, sr = librosa.load(p, sr=16000)
    f, v, _ = librosa.pyin(y, fmin=196, fmax=880, sr=sr, frame_length=1024, hop_length=160, fill_na=np.nan)
    R = {}
    for a, b, n in N:
        x = f[int((a + .2 * (b - a)) * 100):int((a + .8 * (b - a)) * 100) + 1]; x = x[~np.isnan(x)]
        if len(x) < 4: continue
        c = 100 * (librosa.hz_to_midi(np.median(x)) - n); c = (c + 600) % 1200 - 600
        R.setdefault({7: "G", 2: "D", 8: "G#", 4: "E", 9: "A", 11: "B"}.get(n % 12, "other"), []).append(c)
    return lab, R
N = notes(sys.argv[1])
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for lab, R in ex.map(one, sys.argv[2:]):
            print(lab, " | ".join(f"{k}: n {len(R[k])}, median {np.median(R[k]):+.0f} c, as written {sum(abs(x) < 50 for x in R[k])}, raised to major {sum(50 <= x < 150 for x in R[k])}" for k in ("G", "D", "G#", "E", "A", "B") if k in R), flush=True)
