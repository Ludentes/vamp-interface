"""(Copied from exp_output/guide_singers_ru/ace; only the REPO depth changed.) Is a kappa drop a melody loss or the metric reading in-note motion as error? Per score note (the guide's
breath-free score MIDI, on the take's time axis), the median pYIN f0 of the take's separated vocal (the harness's
cached separation) over the middle 60 % of the note, minus the score pitch. A take-wide offset (median deviation,
rounded to whole semitones, so a transposed take is not penalised) is removed. Reports the share of voiced notes
within 50 cents (hit), the median |deviation| of hits, and the share of notes voiced. Medians are robust to vibrato.
Usage (harness env): python take_note_hits.py OUT.json label=AUDIO=SCORE_MIDI ...
"""
import json, sys
from pathlib import Path
import librosa, mido, numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_eval.audio import SR, separate  # noqa: E402

def notes(path):
    mf = mido.MidiFile(path); out, on, t, tempo = [], {}, 0.0, 500000
    for m in mido.merge_tracks(mf.tracks):
        if m.time:
            t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo":
            tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0:
            on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on:
            out.append((on.pop(m.note), t, m.note))
    return sorted(out)

res = {}
for arg in sys.argv[2:]:
    lab, audio, score = arg.split("=", 2)
    v, _ = separate(audio)
    y = librosa.resample(v, orig_sr=SR, target_sr=16000)
    f0, _, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    f0 = np.where(vp >= 0.5, f0, np.nan)
    devs, n_all = [], 0
    for a, b, p in notes(score):
        n_all += 1
        lo, hi = a + 0.2 * (b - a), a + 0.8 * (b - a)
        seg = f0[int(lo * 100):int(hi * 100)]; seg = seg[~np.isnan(seg)]
        if len(seg) >= 3:
            devs.append(float(np.median(1200 * np.log2(seg / 440.0) + 6900 - 100 * p)))
    d = np.array(devs); off = 100 * round(float(np.median(d)) / 100); d = d - off
    hit = np.abs(d) <= 50
    res[lab] = {"notes": n_all, "voiced_share": round(len(d) / n_all, 3), "offset_cents": off,
                "hit_share": round(float(hit.mean()), 3), "hit_med_abs_dev": round(float(np.median(np.abs(d[hit]))), 1)}
    print(lab, res[lab], flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
