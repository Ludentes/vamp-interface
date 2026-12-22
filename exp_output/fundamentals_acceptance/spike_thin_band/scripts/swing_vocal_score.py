"""Scratch (spike_thin_band) swing measure 2, SCORE-GUIDED, written after the blind measure (swing_vocal.py) failed its
control (swung dry guide 0.72, straight 1.15). Pre-registered before it was run on anything:
 - expected onset of every non-breath score note = its time in the guide's score MIDI (score_sung.mid, guide time origin);
 - the actual onset = argmax of the vocal's onset strength (mel flux, hop 256 @22.05k) within +-0.09 s of the expected time
   (+- half the shortest note gap), counted only when the peak rises 2 x MAD over the window median;
 - the song's beat offset d = median(actual - nominal beat time) over the on-beat notes (frac of beat < 0.15 or > 0.85):
   absorbs the laid-back vocal and ACE's global lag;
 - each off-beat note (frac 0.35-0.8): p = (actual - (its beat + d)) / P; ratio = median p / (1 - median p).
 straight 1.0, the swung score reads about 1.44 (0.63 off-beat vs the 0.04-late on-beat).
Also prints the score's own ratio (expected times) as the ceiling. Usage: python swing_vocal_score.py BPM SCORE.mid OUT.json label=AUDIO ...
 (SCORE.mid per call: one score for all labels in the call)"""
import json, sys
import librosa, mido, numpy as np
SR, HOP, K, W = 22050, 256, 2.0, 0.09
FPS = SR / HOP
def notes(path):
    mf = mido.MidiFile(path); t = 0.0; tempo = 500000; on = {}; out = []
    for m in mido.merge_tracks(mf.tracks):
        if m.time: t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo": tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: out.append(on.pop(m.note))
    return sorted(out)
def measure(path, score, bpm):
    P = 60.0 / bpm; ons = notes(score)
    y, _ = librosa.load(path, sr=SR, mono=True)
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP); e = e / (e.max() + 1e-9)
    mad = np.median(np.abs(e - np.median(e))) + 1e-9
    rows = []
    for t in ons:
        q = t / P; k = np.floor(q + 0.15); fr = q - k          # on-beat laid-back notes sit at +0.04
        i0, i1 = max(0, int((t - W) * FPS)), min(len(e), int((t + W) * FPS) + 1)
        if i1 - i0 < 4: continue
        seg = e[i0:i1]; j = int(np.argmax(seg))
        ok = seg[j] - np.median(seg) > K * mad
        rows.append((t, k, fr, (i0 + j) / FPS if ok else None))
    on_b = [(a - k * P) for t, k, fr, a in rows if a is not None and (fr < 0.15 or fr > 0.85) and fr < 0.15 + 1e-9 or False]
    on_b = [(a - k * P) for t, k, fr, a in rows if a is not None and fr < 0.15]
    d = float(np.median(on_b)) if on_b else None
    off = [(a - k * P - d) / P for t, k, fr, a in rows if a is not None and 0.35 < fr < 0.8] if d is not None else []
    off_score = [fr for t, k, fr, a in rows if 0.35 < fr < 0.8]
    on_s = [fr for t, k, fr, a in rows if fr < 0.15]
    res = {"beat_offset_s": None if d is None else round(d, 3), "n_on": len(on_b), "n_off_found": len(off),
           "n_off_score": len(off_score)}
    if off:
        p = float(np.median(off)); res["phase"] = round(p, 3); res["ratio"] = round(p / (1 - p), 3)
    else:
        res["ratio"] = None
    po = float(np.median(off_score)) - float(np.median(on_s)); res["score_ratio"] = round(po / (1 - po), 3)
    return res
if __name__ == "__main__":
    bpm, score, outp = float(sys.argv[1]), sys.argv[2], sys.argv[3]; res = {}
    for a in sys.argv[4:]:
        lab, path = a.split("=", 1); res[lab] = measure(path, score, bpm); print(lab, res[lab], flush=True)
    json.dump(res, open(outp, "w"), indent=1)
