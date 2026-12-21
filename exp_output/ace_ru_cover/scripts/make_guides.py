"""Guide variants for the RU cover spike (H1), all on the time origin of an existing final_v3 guide.

Each variant = a lead (the melody) + the SAME steady accompaniment as final_v3 (render_guides.steady, same chords,
same t_from), mixed as render_guides does: norm(norm(lead) + 0.5 * norm(acc)). Optionally cropped to the first N
lyric lines (screening excerpt).

Leads:
  orig    the final_v3 guide's own audio (Awata vocal + accompaniment), only cropped
  la      a synthetic vocalise: additive glottal source through female /a/ formants, 5.5 Hz vibrato after 150 ms,
          each note starts with a short /l/-like transition (F1 rises 350 -> 850 Hz over 60 ms, 35 ms level dip),
          so every note is a sung "la" with no real words
  flute   a clean lead instrument: additive, mostly odd + weak even harmonics, soft attack, light breath noise,
          mild vibrato; one note per score note, 20 ms gap before each onset
  sine    a pure sine lead (the most word-free and timbre-free guide)
The melody comes from the guide's breath-free score MIDI (NAME_score_sung.mid), so the lead and the score agree.

Writes OUT/<name>_guide.flac, <name>_score_sung.mid (cropped), <name>.json (fields run_cover.py needs) and, when
cropping, the first-N-lines lyric file.
Usage: python make_guides.py BASE_GUIDE.json KIND OUT_DIR [--lines N] [--lyrics FILE] [--name NAME]
Run with exp_output/music_symbolic/probes/uvrun.sh (librosa, soundfile, mido).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
import render_guides as RG  # noqa: E402

SR = RG.SR


def hz(p):
    return 440.0 * 2 ** ((np.asarray(p, float) - 69) / 12)


def f0_track(notes, total, glide_s=0.03, vib_cents=30.0, vib_rate=5.5, vib_delay=0.15):
    """Per-sample f0 (Hz, 0 = silent), with short glides between touching notes and delayed vibrato."""
    f0 = np.zeros(total)
    t_since = np.zeros(total)
    for i, (on, off, p) in enumerate(notes):
        a, b = int(on * SR), min(total, int(off * SR))
        if b <= a:
            continue
        seg = np.full(b - a, hz(p))
        if i and abs(notes[i - 1][1] - on) < 0.02:            # legato: glide from the previous pitch
            g = min(b - a, int(glide_s * SR))
            seg[:g] = hz(notes[i - 1][2]) * (hz(p) / hz(notes[i - 1][2])) ** np.linspace(0, 1, g)
        f0[a:b] = seg
        t_since[a:b] = np.arange(b - a) / SR
    depth = np.clip((t_since - vib_delay) / 0.2, 0, 1) * vib_cents
    vib = 2 ** (depth * np.sin(2 * np.pi * vib_rate * np.arange(total) / SR) / 1200)
    return f0 * vib, t_since


def note_env(notes, total, attack=0.02, release=0.06, dip_s=0.0, dip_db=0.0):
    e = np.zeros(total)
    for on, off, _ in notes:
        a, b = int(on * SR), min(total, int(off * SR))
        n = b - a
        if n <= 0:
            continue
        x = np.ones(n)
        na, nr = min(n, int(attack * SR)), min(n, int(release * SR))
        x[:na] = np.linspace(0, 1, na)
        x[n - nr:] *= np.linspace(1, 0, nr)
        if dip_s:
            nd = min(n, int(dip_s * SR))
            x[:nd] *= 10 ** (-dip_db / 20 * np.linspace(1, 0, nd))
        e[a:b] = np.maximum(e[a:b], x)
    return e


def formant_gain(f, formants):
    """Sum of resonance magnitudes (2nd-order peak, bandwidth bw) at frequency f (array)."""
    g = np.zeros_like(f)
    for fc, bw, amp in formants:
        g += amp / np.sqrt(1 + ((f - fc) / (bw / 2)) ** 2)
    return g


def synth_la(notes, total):
    f0, t_since = f0_track(notes, total)
    env = note_env(notes, total, attack=0.015, release=0.07, dip_s=0.035, dip_db=12)
    # F1 transition at each onset ("l" -> "a"); F2, F3 fixed (female /a/)
    f1 = 850 - 500 * np.clip(1 - t_since / 0.06, 0, 1)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(total)
    voiced = f0 > 0
    kmax = int(9000 / max(1.0, f0[voiced].min())) if voiced.any() else 1
    for k in range(1, kmax + 1):
        fk = k * f0
        ok = voiced & (fk < 9000)
        if not ok.any():
            continue
        src = 1.0 / k                                          # -6 dB/oct source (radiated glottal ~ 1/k)
        g = np.zeros(total)
        g[ok] = (formant_gain(fk[ok], [(1220, 120, 0.7), (2810, 180, 0.35), (3800, 250, 0.15)])
                 + 1.0 / np.sqrt(1 + ((fk[ok] - f1[ok]) / 50) ** 2))
        y += src * g * np.sin(k * phase)
    rng = np.random.default_rng(0)
    y += 0.002 * rng.standard_normal(total) * env                # a little breath
    return y * env


def synth_flute(notes, total):
    f0, _ = f0_track(notes, total, glide_s=0.0, vib_cents=15.0, vib_delay=0.25)
    gap = [(on + 0.0, off - 0.02, p) for on, off, p in notes]   # a short gap before each next onset
    env = note_env(gap, total, attack=0.04, release=0.05)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = sum(a * np.sin(k * phase) for k, a in [(1, 1.0), (2, 0.25), (3, 0.3), (4, 0.06), (5, 0.08)])
    rng = np.random.default_rng(1)
    noise = np.convolve(rng.standard_normal(total), np.ones(8) / 8, mode="same")
    return (y + 0.03 * noise * (f0 > 0)) * env


def synth_sine(notes, total):
    f0, _ = f0_track(notes, total, glide_s=0.0, vib_cents=0.0)
    gap = [(on, off - 0.02, p) for on, off, p in notes]
    return np.sin(2 * np.pi * np.cumsum(f0) / SR) * note_env(gap, total, attack=0.02, release=0.04)


def crop_notes(notes, t_end):
    return [(a, min(b, t_end), p) for a, b, p in notes if a < t_end - 0.05]


def write_lines(src: Path, n: int, out: Path):
    """First n lyric lines of our format (header, lang and section tags kept up to the n-th line)."""
    keep, k = [], 0
    for ln in src.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and not s.lower().startswith("lang:") and not s.startswith("["):
            if k == n:
                break
            k += 1
        keep.append(ln)
    while keep and (not keep[-1].strip() or keep[-1].strip().startswith("[")):
        keep.pop()                                   # no dangling section tag after the last kept line
    out.write_text("\n".join(keep).rstrip("\n") + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("kind", choices=["orig", "la", "flute", "sine"])
    ap.add_argument("out")
    ap.add_argument("--lines", type=int, default=0, help="crop to the first N lyric lines (0 = full)")
    ap.add_argument("--lyrics", default=None, help="our lyric file (needed with --lines)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    base = json.loads(Path(a.base).read_text())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = Path(base["build"])
    score = json.loads((build / "logs/score.json").read_text())
    sung_mid = Path(base["score_midi"]).with_name(f"{base['name']}_score_sung.mid")
    notes = RG.midi_notes(sung_mid)                                     # guide time origin
    bpm = base["bpm"]
    beat_s, bar_s = 60.0 / bpm, 240.0 / bpm
    total = int(round(base["seconds"] * SR))
    t_end = base["seconds"]
    if a.lines:
        span = score["line_spans_q"][a.lines - 1]
        t_end = min(base["seconds"], span[1] * beat_s - base["shift_s"] + bar_s)   # one bar after the N-th line
    name = a.name or f"{base['name']}_{a.kind}" + (f"_l{a.lines}" if a.lines else "")
    if a.kind == "orig":
        mix, _ = sf.read(base["audio"], always_2d=True)
        mix = mix.mean(1)[:total]
        mix = np.pad(mix, (0, total - len(mix)))
    else:
        lead = {"la": synth_la, "flute": synth_flute, "sine": synth_sine}[a.kind](notes, total)
        acc = RG.steady(score["chords"], beat_s, base["shift_s"], base["shift_s"] + base["seconds"] - 2.0, total)
        fade = np.ones(total)
        fade[-int(2.0 * SR):] = np.linspace(1, 0, int(2.0 * SR))
        mix = RG.norm(RG.norm(lead) + 0.5 * RG.norm(acc * fade))
    n_end = int(round(t_end * SR))
    mix = mix[:n_end].copy()
    if a.lines:
        nf = int(1.0 * SR)
        mix[-nf:] *= np.linspace(1, 0, nf)
    audio = out / f"{name}_guide.flac"
    sf.write(audio, np.stack([mix, mix], 1).astype(np.float32), SR)
    cn = crop_notes(notes, t_end)
    smid = out / f"{name}_score_sung.mid"
    RG.write_midi(cn, 0.0, bpm, smid)
    meta = {"name": name, "base": a.base, "kind": a.kind, "lines": a.lines, "bpm": bpm, "keyscale": base["keyscale"],
            "seconds": len(mix) / SR, "audio": str(audio), "score_midi": str(smid), "n_notes": len(cn),
            "first_note_s": cn[0][0], "vocal_median": float(np.median([p for *_, p in cn]))}
    if a.lines:
        if not a.lyrics:
            ap.error("--lines needs --lyrics")
        lf = out / f"{Path(a.lyrics).stem}.l{a.lines}.txt"
        write_lines(Path(a.lyrics), a.lines, lf)
        meta["lyrics_excerpt"] = str(lf)
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("name", "seconds", "n_notes", "first_note_s")}))


if __name__ == "__main__":
    main()
