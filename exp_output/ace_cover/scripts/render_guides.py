"""Render cover guides from a symbolic build (scripts/music_symbolic/build.py --tempo flat output).

Guides (48 kHz stereo FLAC, same timeline as <build>/midi/vocal_plain.mid):
  a_synth   vocal melody as a voice-like synth (band-limited saw through a vowel-ish formant filter, vibrato)
            + block chords (soft additive pads) from <build>/logs/score.json
  b_chiaki  the build's own CHiAKi vocal + Salamander piano mix (<build>/final/<name>.flac), resampled to 48 kHz
  c_melody  the synth melody alone
Writes <out>/<song>_{a_synth,b_chiaki,c_melody}.flac and <out>/<song>_guide.json (timeline, key, notes).

Usage: python render_guides.py BUILD_DIR SONG_NAME OUT_DIR
"""
import json
import sys
from pathlib import Path

import librosa
import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, sosfilt

SR = 48000
NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi_notes(path):
    """[(onset_s, offset_s, pitch)] from a MIDI file with tempo changes."""
    mf = mido.MidiFile(path)
    out, on = [], {}
    t, tempo = 0.0, 500000
    for msg in mido.merge_tracks(mf.tracks):
        if msg.time:
            t += mido.tick2second(msg.time, mf.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            on[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in on:
            out.append((on.pop(msg.note), t, msg.note))
    return sorted(out), mf



def chord_pitches(name):
    """'Bbmaj7' / 'F#m' / 'C/E' / 'Am7' -> pitch classes (root first) and bass pc."""
    name, _, bass = name.partition("/")
    root = NAMES[name[0]] + (1 if name[1:2] == "#" else -1 if name[1:2] == "b" else 0)
    q = name[1 + (name[1:2] in "#b"):] if len(name) > 1 else ""
    third = 3 if q.startswith("m") and not q.startswith("maj") else 4
    pcs = [root, root + third, root + 7]
    if "maj7" in q:
        pcs.append(root + 11)
    elif "7" in q:
        pcs.append(root + 10)
    if "dim" in q:
        pcs[2] = root + 6
    b = root
    if bass:
        b = NAMES[bass[0]] + (1 if bass[1:2] == "#" else -1 if bass[1:2] == "b" else 0)
    return [p % 12 for p in pcs], b % 12


def env(n, a=0.02, r=0.08):
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def voice(notes, total):
    """Saw with vibrato -> two vowel formants ('ah', ~700/1200 Hz) + body lowpass. Legato within 30 ms gaps."""
    y = np.zeros(total)
    for on, off, p in notes:
        i0, i1 = int(on * SR), min(total, int(off * SR) + int(0.03 * SR))
        n = i1 - i0
        if n <= 0:
            continue
        tt = np.arange(n) / SR
        f0 = 440 * 2 ** ((p - 69) / 12)
        vib = 1 + 0.006 * np.sin(2 * np.pi * 5.2 * tt) * np.clip(tt / 0.25, 0, 1)
        ph = 2 * np.pi * np.cumsum(f0 * vib) / SR
        k = np.arange(1, int(min(40, 16000 // f0)) + 1)
        saw = (np.sin(np.outer(ph, k)) / k).sum(axis=1)
        y[i0:i1] += saw * env(n, 0.04, 0.06)
    out = np.zeros_like(y)
    for fc, bw, g in [(700, 130, 1.0), (1150, 150, 0.6), (2600, 250, 0.25)]:
        sos = butter(2, [fc - bw, fc + bw], btype="band", fs=SR, output="sos")
        out += g * sosfilt(sos, y)
    sos = butter(2, 3500, fs=SR, output="sos")
    out += 0.3 * sosfilt(sos, y)
    return out


def pads(chords, beat_s, end_s, total):
    """Block chords: bass note (octave 2-3) + close voicing around C4, additive sines, slow attack."""
    y = np.zeros(total)
    for i, (q, name) in enumerate(chords):
        t0 = q * beat_s
        t1 = chords[i + 1][0] * beat_s if i + 1 < len(chords) else end_s
        i0, i1 = int(t0 * SR), min(total, int(t1 * SR))
        n = i1 - i0
        if n <= 0:
            continue
        pcs, bass = chord_pitches(name)
        pitches = [36 + bass, 48 + bass] + [55 + ((pc - 55) % 12) for pc in pcs]
        tt = np.arange(n) / SR
        for p in pitches:
            f = 440 * 2 ** ((p - 69) / 12)
            amp = 0.5 if p < 50 else 0.3
            y[i0:i1] += amp * (np.sin(2 * np.pi * f * tt) + 0.2 * np.sin(4 * np.pi * f * tt)) * env(n, 0.08, 0.25)
    return y


def norm(x, peak_db=-3.0):
    return x / (np.abs(x).max() + 1e-9) * 10 ** (peak_db / 20)


def main():
    build, song, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    notes, mf = midi_notes(build / "midi/vocal_plain.mid")
    score = json.loads((build / "logs/score.json").read_text())
    tempo_log = json.loads((build / "logs/tempo.json").read_text())
    bpm = score["bpm"]
    beat_s = 60.0 / bpm
    end_s = max(score["form"]["song_quarters"] * beat_s, notes[-1][1]) + 2.0
    total = int(end_s * SR)
    v = voice(notes, total)
    ch = pads(score["chords"], beat_s, end_s - 2.0, total)
    a = norm(norm(v) + 0.45 * norm(ch))
    c = norm(v)
    for tag, x in [("a_synth", a), ("c_melody", c)]:
        sf.write(out / f"{song}_{tag}.flac", np.stack([x, x], 1).astype(np.float32), SR)
    fin = next((build / "final").glob("*.flac"))
    b, _ = librosa.load(fin, sr=SR, mono=False)
    b = b if b.ndim == 2 else np.stack([b, b])
    sf.write(out / f"{song}_b_chiaki.flac", b.T.astype(np.float32), SR)
    pitches = [p for _, _, p in notes]
    meta = {"build": str(build), "bpm": bpm, "key": score["form"]["key"],
            "transpose_semitones": score["form"]["transpose_semitones"],
            "vocal_range": [min(pitches), max(pitches)], "vocal_median": float(np.median(pitches)),
            "seconds": {"a_synth": total / SR, "b_chiaki": b.shape[-1] / SR},
            "first_note_s": notes[0][0], "last_note_off_s": notes[-1][1], "n_notes": len(notes),
            "score_midi": str(build / "midi/vocal_plain.mid"), "tempo_mode": tempo_log.get("mode", tempo_log.get("tempo")),
            "chords": score["chords"]}
    (out / f"{song}_guide.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("key", "vocal_range", "vocal_median", "seconds", "first_note_s")}))


if __name__ == "__main__":
    main()
