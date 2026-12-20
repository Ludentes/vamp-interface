"""Guides v2: short intro + steady, fuller accompaniment (Kirill 2026-12-20: "first 40 seconds of very little is
still weak"; in cover mode the guide sets the structure, so a long intro and a sparse verse are copied by ACE).

Changes vs render_guides.py (v1 guides stay as the control cell):
  * timeline shifted by whole bars so that one bar (+ the pickup) precedes the first sung note (singing at ~6-7 s);
    the song ends 2 bars after the last sung note (+ 2 s ring);
  * accompaniment "steady": bass on beats 1 and 3, continuous 8th-note arpeggio over the chord tones (piano-like
    decaying partials), a soft sustained pad; no empty bars anywhere;
Guides (48 kHz stereo FLAC):
  a_steady   synth voice (same as v1 a_synth) + steady accompaniment
  b_steady   the build's CHiAKi vocal stem (with reverb) + steady accompaniment (replaces the sparse piano)
  c_trim     synth voice alone, same timeline
Writes <out>/<song>_{a_steady,b_steady,c_trim}.flac, <out>/<song>_v2_score.mid (shifted vocal MIDI, constant
tempo: the reference for melody scoring) and <out>/<song>_guide_v2.json.
Usage: python render_guides_v2.py BUILD_DIR SONG_NAME OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

import librosa
import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_guides import SR, chord_pitches, env, midi_notes, norm, voice  # noqa: E402


def piano_note(f, n, amp):
    tt = np.arange(n) / SR
    y = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * f * k * tt) * np.exp(-tt * (2.0 + 1.5 * k)) for k in range(1, 6))
    return amp * y * env(n, 0.004, 0.03)


def steady(chords, beat_s, t_from, t_to, total):
    """Chords [(quarter, name)] on the original timeline; output on the shifted one (t - t_from)."""
    y = np.zeros(total)
    spans = []
    for i, (q, name) in enumerate(chords):
        q1 = chords[i + 1][0] if i + 1 < len(chords) else math.inf
        spans.append((q, q1, name))
    first_q = spans[0][0]
    if first_q > 0:  # a pickup before the first chord: hold the first chord from 0
        spans.insert(0, (0.0, first_q, spans[0][2]))
    eighth = beat_s / 2
    k = 0
    t = math.ceil(t_from / eighth) * eighth
    while t < t_to:
        q = t / beat_s
        name = next(nm for a, b, nm in spans if a <= q + 1e-6 < b)
        pcs, bass = chord_pitches(name)
        i0 = int((t - t_from) * SR)
        n = min(total - i0, int(1.2 * SR))
        if n <= 0:
            break
        step = int(round(q * 2))
        if step % 4 == 0:  # beats 1 and 3: bass octave
            for p in (36 + bass, 48 + bass):
                y[i0:i0 + n] += piano_note(440 * 2 ** ((p - 69) / 12), n, 0.55)
        arp = [55 + ((pcs[j] - 55) % 12) for j in (0, 2, 1, 2)] + [67 + ((pcs[1] - 67) % 12)]
        p = arp[step % len(arp)]
        y[i0:i0 + n] += piano_note(440 * 2 ** ((p - 69) / 12), n, 0.35)
        k += 1
        t += eighth
    # soft pad: chord tones around C4, sustained
    for a, b, name in spans:
        s0, s1 = max(a * beat_s, t_from), min(b * beat_s, t_to)
        if s1 <= s0:
            continue
        i0, i1 = int((s0 - t_from) * SR), min(total, int((s1 - t_from) * SR))
        tt = np.arange(i1 - i0) / SR
        pcs, _ = chord_pitches(name)
        for pc in pcs[:3]:
            f = 440 * 2 ** ((60 + ((pc - 60) % 12) - 69) / 12)
            y[i0:i1] += 0.08 * np.sin(2 * np.pi * f * tt) * env(i1 - i0, 0.1, 0.3)
    return y


def write_midi(notes, shift, bpm, path):
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ev = []
    for on, off, p in notes:
        ev += [(on - shift, 1, p), (off - shift, 0, p)]
    last = 0
    for t, kind, p in sorted(ev):
        tick = int(round(mido.second2tick(t, 480, mido.bpm2tempo(bpm))))
        tr.append(mido.Message("note_on", note=p, velocity=90 if kind else 0, time=tick - last))
        last = tick
    mf.save(path)


def main():
    build, song, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    notes, _ = midi_notes(build / "midi/vocal_plain.mid")
    score = json.loads((build / "logs/score.json").read_text())
    bpm = score["bpm"]
    beat_s, bar_s = 60.0 / bpm, 240.0 / bpm
    first_bar = notes[0][0] / bar_s
    shift_bars = max(0, math.floor(first_bar + 1e-6) - 1)
    t_from = shift_bars * bar_s
    t_end = (math.ceil(notes[-1][1] / bar_s - 1e-6) + 2) * bar_s
    total = int((t_end - t_from + 2.0) * SR)
    sh = [(a - t_from, b - t_from, p) for a, b, p in notes]
    v = voice(sh, total)
    acc = steady(score["chords"], beat_s, t_from, t_end, total)
    fade = np.ones(total)
    nf = int(2.0 * SR)
    fade[-nf:] = np.linspace(1, 0, nf)
    acc *= fade
    a = norm(norm(v) + 0.5 * norm(acc))
    stem = next(p for p in (build / "final/stems").glob("*_vocal.flac"))
    vb, _ = librosa.load(stem, sr=SR, mono=True)
    vb = vb[int(t_from * SR):][:total]
    vb = np.pad(vb, (0, total - len(vb)))
    b = norm(norm(vb) + 0.5 * norm(acc))
    for tag, x in [("a_steady", a), ("b_steady", b), ("c_trim", norm(v))]:
        sf.write(out / f"{song}_{tag}.flac", np.stack([x, x], 1).astype(np.float32), SR)
    write_midi(notes, t_from, bpm, out / f"{song}_v2_score.mid")
    pitches = [p for _, _, p in notes]
    meta = {"build": str(build), "bpm": bpm, "key": score["form"]["key"], "version": 2,
            "transpose_semitones": score["form"]["transpose_semitones"], "shift_bars": shift_bars,
            "shift_s": t_from, "vocal_range": [min(pitches), max(pitches)], "vocal_median": float(np.median(pitches)),
            "seconds": {k: total / SR for k in ("a_steady", "b_steady", "c_trim")},
            "first_note_s": sh[0][0], "last_note_off_s": sh[-1][1], "n_notes": len(notes),
            "score_midi": str(out / f"{song}_v2_score.mid"), "accompaniment": "steady 8th arpeggio + bass + pad",
            "chords": score["chords"]}
    (out / f"{song}_guide_v2.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("shift_bars", "first_note_s", "seconds", "key")}))


if __name__ == "__main__":
    main()
