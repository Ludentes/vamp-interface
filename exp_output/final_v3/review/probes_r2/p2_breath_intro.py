"""Probe p2: breath ("AP") notes in vocal_plain.mid drive render_guides' intro length and land in the score MIDI.
For every final_v3 build: first note (breath or sung), shift_bars as render_guides computes it with and without
breaths, and for each existing guide JSON: n_notes vs sung notes, first_note_s vs the first sung onset.
Then: alignment of the acc-none guide audio (dry vocal only) to its score MIDI (lag of max correlation between the
vocal RMS envelope and the sung-note activity), to check the score MIDI and the audio share a time origin.
Run: uv run --no-project --with numpy --with soundfile --with librosa --with mido python -I p2_breath_intro.py
"""
import json
import math
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

A = Path(__file__).resolve().parents[2]
for p in sorted(A.glob("builds/*/logs/score.json")):
    s = json.loads(p.read_text())
    bpm = s["bpm"]
    v = s["vocal"]
    first = min(v, key=lambda x: x["onset_q"])
    sung = min((x for x in v if x["kind"] != "breath"), key=lambda x: x["onset_q"])
    sb = lambda q: max(0, math.floor(q / 4 + 1e-6) - 1)  # noqa: E731  quarters -> bars (4/4)
    nb = sum(x["kind"] == "breath" for x in v)
    print(f"{p.parts[-3]:18s} first={first['kind']}@{first['onset_q']}q sung@{sung['onset_q']}q "
          f"shift_bars with breaths {sb(first['onset_q'])}, without {sb(sung['onset_q'])}; breaths {nb}/{len(v)}")
print()
for g in sorted(A.glob("guides/*.json")):
    m = json.loads(g.read_text())
    print(f"{g.stem:28s} shift_bars={m['shift_bars']} first_note_s={m['first_note_s']:.2f} n_notes={m['n_notes']}")


def notes(path):
    mf = mido.MidiFile(path)
    t, tempo, on, out = 0.0, 500000, {}, []
    for msg in mido.merge_tracks(mf.tracks):
        t += mido.tick2second(msg.time, mf.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            on[msg.note] = t
        elif msg.type in ("note_on", "note_off") and msg.note in on:
            out.append((on.pop(msg.note), t, msg.note))
    return sorted(out)


g = json.loads((A / "guides/v3_en_c1_acc-none.json").read_text())
y, sr = sf.read(g["audio"])
y = y.mean(1)
hop = sr // 100
rms = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, "same")[::hop])
act = np.zeros_like(rms)
for a, b, _ in notes(g["score_midi"]):
    act[int(a * 100):int(b * 100)] = 1
lags = range(-30, 31)
cor = [np.corrcoef(np.roll(act, k), rms)[0, 1] for k in lags]
print(f"\nacc-none guide vs its score MIDI: best lag {list(lags)[int(np.argmax(cor))] * 10} ms (corr {max(cor):.3f}); "
      f"first audio > -30 dBFS at {np.argmax(rms > 10 ** (-30 / 20) * rms.max()) / 100:.2f} s, "
      f"first score note {notes(g['score_midi'])[0][0]:.2f} s")
