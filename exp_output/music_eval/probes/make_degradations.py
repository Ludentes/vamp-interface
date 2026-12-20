"""Controlled degradations for the sensitivity tests (validation step a).

Base A: the ACE EN reference (exp_output/music_symbolic/finals/umka_en_ace_reference_best_of_16.flac), which Kirill
called "pretty good" except the long pauses. Base B: the symbolic en_s5 master, the only base with a true score
(its vocal.mid follows the audio's tempo map), for the melody tests.

Line spans for drop/repeat come from the harness's own Whisper alignment of base A (results/clean JSON).
Writes exp_output/music_eval/audio/deg/*.flac (git-ignored) and probes/degradations.csv (the batch list).

    bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/make_degradations.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval import evaluate as E  # noqa: E402
from scripts.music_eval.audio import vocal_segments, separate  # noqa: E402

OUT = ROOT / "exp_output/music_eval/audio/deg"
OUT.mkdir(parents=True, exist_ok=True)
A = ROOT / "exp_output/music_symbolic/finals/umka_en_ace_reference_best_of_16.flac"
A_LYR = ROOT / "exp_output/ace_aas/scripts/workflows/lyrics_umka_en.txt"
B = ROOT / "exp_output/music_symbolic/finals/umka_en_final_en_s5.flac"
B_LYR = ROOT / "data/song_spec/lyrics/umka.en.txt"
B_MID = ROOT / "exp_output/music_symbolic/en_s5/midi/vocal.mid"
RNG = np.random.default_rng(20261221)


def rd(p):
    x, sr = sf.read(str(p), always_2d=True, dtype="float32")
    return x, sr


def wr(name, x, sr):
    p = OUT / f"{name}.flac"
    peak = np.max(np.abs(x))
    if peak > 0.99:
        x = x * (0.99 / peak)
    sf.write(p, x, sr)
    return p


def reverb(x, sr, room, wet, dry):
    from pedalboard import Pedalboard, Reverb
    return Pedalboard([Reverb(room_size=room, wet_level=wet, dry_level=dry, damping=0.3)])(x.T.copy(), sr).T


def pitch(x, sr, st):
    from pedalboard import PitchShift
    return PitchShift(semitones=st)(x.T.copy(), sr).T


def ringmod(x, sr, mix, fc=440.0):
    t = np.arange(len(x)) / sr
    return x * (1 - mix) + mix * x * np.sin(2 * np.pi * fc * t)[:, None]


def comb(x, sr, g, delay_ms=3.0):
    from scipy.signal import lfilter
    d = int(sr * delay_ms / 1000)
    a = np.zeros(d + 1); a[0] = 1; a[d] = -g
    return lfilter([1 - g], a, x, axis=0).astype(np.float32)


def noise(x, snr_db):
    p = np.mean(x ** 2)
    n = RNG.standard_normal(x.shape).astype(np.float32)
    return x + n * np.sqrt(p / 10 ** (snr_db / 10))


def clicks(x, sr, n, segs):
    y = x.copy()
    ts = []
    for _ in range(n):
        a, b = segs[RNG.integers(len(segs))]
        t = RNG.uniform(a, b)
        i = int(t * sr)
        y[i:i + 2] += 0.6 * np.sign(RNG.standard_normal())
        ts.append(round(t, 2))
    return y, ts


def main():
    x, sr = rd(A)
    rows = []

    def add(label, path, base_lyr=A_LYR, score="", note=""):
        rows.append({"label": label, "audio": str(path), "lang": "en", "lyrics": str(base_lyr), "score": score,
                     "note": note})

    add("A_clean", A)
    clean_json = ROOT / "exp_output/music_eval/results/validation/A_clean.json"
    if clean_json.exists():
        clean = json.loads(clean_json.read_text())
    else:
        clean = E.evaluate(str(A), "en", str(A_LYR), None, None, aesthetics=False)
    lines = clean["dims"]["completeness"]["by_asr"]["whisper"]["lines"]
    starts = [ln["time"][0] if ln["time"] else None for ln in lines]
    # re-encode of the clean file (new sha256: separation and ASR rerun from scratch) for repeatability
    add("A_reencode_wav", wr("A_reencode", x, sr), note="repeatability: identical audio, fresh cache")
    v, _ = separate(str(A))
    segs = vocal_segments(v, sr)
    # insert silence: 6 s and 12 s of digital silence after line 4 (between verse and chorus)
    k = 4
    cut = int((starts[k] - 0.3) * sr)
    for s in (6, 12):
        add(f"A_silence_{s}s", wr(f"A_silence_{s}s", np.concatenate([x[:cut], np.zeros((s * sr, x.shape[1]), np.float32), x[cut:]]), sr),
            note=f"{s} s silence at {cut / sr:.1f} s")
    # drop / repeat line 2 (index 1): span = its first word - 0.15 s .. next line's first word - 0.15 s
    li = 1
    a, b = int((starts[li] - 0.15) * sr), int((starts[li + 1] - 0.15) * sr)
    add("A_drop_line2", wr("A_drop_line2", np.concatenate([x[:a], x[b:]]), sr), note=f"cut {a / sr:.2f}-{b / sr:.2f} s")
    add("A_repeat_line2", wr("A_repeat_line2", np.concatenate([x[:b], x[a:b], x[b:]]), sr), note=f"dup {a / sr:.2f}-{b / sr:.2f} s")
    for name, (room, wet, dry) in {"low": (0.4, 0.12, 0.9), "mid": (0.75, 0.3, 0.75), "high": (0.95, 0.55, 0.5)}.items():
        add(f"A_reverb_{name}", wr(f"A_reverb_{name}", reverb(x, sr, room, wet, dry), sr), note=f"room {room} wet {wet}")
    # late reverb build-up (Kirill on the RU ACE picks): wet only from 60 % of the song on, 3 s crossfade
    c0, c1 = int(0.6 * len(x)), int(0.6 * len(x)) + 3 * sr
    fade = np.concatenate([np.zeros(c0), np.linspace(0, 1, c1 - c0), np.ones(len(x) - c1)]).astype(np.float32)[:, None]
    for name, (room, wet, dry) in {"mid": (0.75, 0.3, 0.75), "high": (0.95, 0.55, 0.5)}.items():
        add(f"A_reverb_late_{name}", wr(f"A_reverb_late_{name}", x * (1 - fade) + reverb(x, sr, room, wet, dry) * fade, sr),
            note=f"reverb {name} from {c0 / sr:.0f} s on")
    for st in (-3, 3):
        add(f"A_pitch_{st:+d}", wr(f"A_pitch_{st:+d}", pitch(x, sr, st), sr), note="register test")
    for m in (0.3, 0.6):
        add(f"A_ringmod_{m}", wr(f"A_ringmod_{m}", ringmod(x, sr, m), sr))
    for g in (0.5, 0.8):
        add(f"A_comb_{g}", wr(f"A_comb_{g}", comb(x, sr, g), sr), note="3 ms feedback comb")
    for n in (5, 20):
        y, ts = clicks(x, sr, n, segs)
        add(f"A_clicks_{n}", wr(f"A_clicks_{n}", y, sr), note=f"clicks at {ts}")
    for snr in (20, 10, 0):
        add(f"A_noise_{snr}dB", wr(f"A_noise_{snr}dB", noise(x, snr), sr))
    # melody tests on B (true score)
    xb, srb = rd(B)
    add("B_clean", B, B_LYR, str(B_MID))
    for st in (-12, -3, 3, 12):
        add(f"B_pitch_{st:+d}", wr(f"B_pitch_{st:+d}", pitch(xb, srb, st), srb), B_LYR, str(B_MID))
    add("B_wrongscore_ru_s5", B, B_LYR, str(ROOT / "exp_output/music_symbolic/ru_s5/midi/vocal.mid"), note="control")
    add("B_wrongscore_en_S2", B, B_LYR, str(ROOT / "exp_output/music_symbolic/en_S2/midi/vocal.mid"), note="control")
    add("B_stretch_1.08", wr("B_stretch_1.08", _stretch(xb, srb, 1 / 1.08), srb), B_LYR, str(B_MID),
        note="time-stretched 8 % slower, pitch kept: DTW must recover")
    # slow start / energy arc (added 2026-12-20 after "first 40 seconds of very little is still weak"):
    # B's vocal enters at ~13.5 s; lengthen its instrumental intro by looping its first 10 s, or attenuate the
    # first 40 s (1 s ramp back to unity). A (39.8 s intro) trimmed to start 2 s before its first vocal must improve.
    head = xb[: 10 * srb]
    for k in (1, 2):
        add(f"B_intro_plus{10 * k}s", wr(f"B_intro_plus{10 * k}s", np.concatenate([head] * k + [xb]), srb), B_LYR, "",
            note=f"intro +{10 * k} s")
    for db in (6, 10):
        g = np.ones(len(xb), np.float32)
        g[: 40 * srb] = 10 ** (-db / 20)
        ramp = np.linspace(10 ** (-db / 20), 1, srb, dtype=np.float32)
        g[40 * srb: 41 * srb] = ramp
        add(f"B_start_minus{db}dB", wr(f"B_start_minus{db}dB", xb * g[:, None], srb), B_LYR, "", note=f"first 40 s -{db} dB")
    first_vocal = segs[0][0]
    add("A_intro_trimmed", wr("A_intro_trimmed", x[int(max(0, first_vocal - 2) * sr):], sr),
        note=f"intro cut to 2 s before the first vocal ({first_vocal:.1f} s)")
    with open(ROOT / "exp_output/music_eval/probes/degradations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "audio", "lang", "lyrics", "score", "note"])
        w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")


def _stretch(x, sr, rate):
    from pedalboard import time_stretch
    return time_stretch(x.T.copy(), sr, stretch_factor=rate).T


if __name__ == "__main__":
    main()
