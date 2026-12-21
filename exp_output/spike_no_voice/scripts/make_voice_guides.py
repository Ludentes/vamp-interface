"""Guides for the no-synthetic-voice spike: the A0 guide's exact accompaniment and mix, with the vocal part swapped.

A0's guide (exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_guide.flac) was made by
scripts.music_symbolic.guide: mix = norm(norm(vocal) + 0.5 * norm(steady_acc * fade)), mono duplicated to stereo,
on the time origin t_from = shift_s. This script rebuilds that mix with the same accompaniment and a different lead:

  recon      the A0 vocal stem itself (check: must reproduce A0's guide audio)
  sine       pure sine lead from the score MIDI (ace_ru_cover make_guides.synth_sine)
  flute      additive flute lead from the score MIDI (ace_ru_cover make_guides.synth_flute)
  file=PATH  any vocal WAV/FLAC already on the BUILD timeline (same as the build's vocal_dry stem, e.g. an SVC
             conversion of that stem); cropped from t_from like guide.py does
  guidefile=PATH  a vocal already on the GUIDE timeline (t=0 = guide start), e.g. a score-rendered singer

Writes OUT/<name>_guide.flac, <name>_score_sung.mid (copy of A0's), <name>.json (run_cover.py fields), and
<name>_lead.flac (the lead alone, guide timeline) for leak/separation checks.
Usage: python make_voice_guides.py KIND NAME [--base A0_GUIDE_JSON] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
REPO = ARCH.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "exp_output/ace_ru_cover/scripts"))
from scripts.music_symbolic import guide as G  # noqa: E402
import make_guides as MG  # noqa: E402

SR = G.SR
A0 = REPO / "exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("name")
    ap.add_argument("--base", default=str(A0))
    ap.add_argument("--out", default=str(ARCH / "guides"))
    ap.add_argument("--peak-mix", action="store_true", help="guide.py's plain peak-normalised mix (lead not matched)")
    a = ap.parse_args(argv)
    base = json.loads(Path(a.base).read_text())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = Path(base["build"])
    score = json.loads((build / "logs/score.json").read_text())
    beat_s = 60.0 / score["bpm"]
    t_from, total = base["shift_s"], int(round(base["seconds"] * SR))
    bar_s = 240.0 / score["bpm"]
    notes_b = G.sung_notes(G.midi_notes(build / "midi/vocal_plain.mid"), score)
    t_end = (np.ceil(notes_b[-1][1] / bar_s - 1e-6) + 2) * bar_s
    acc = G.steady(score["chords"], beat_s, t_from, t_end, total)
    fade = np.ones(total)
    fade[-int(2.0 * SR):] = np.linspace(1, 0, int(2.0 * SR))
    acc *= fade
    sung_mid = Path(base["score_midi"]).with_name(f"{base['name']}_score_sung.mid")
    notes = G.midi_notes(sung_mid)                                     # guide time origin
    if a.kind == "recon" or a.kind.startswith("file="):
        stem = base["vocal_stem"] if a.kind == "recon" else a.kind.split("=", 1)[1]
        v, _ = librosa.load(stem, sr=SR, mono=True)
        v = v[int(round(t_from * SR)):][:total]
        v = np.pad(v, (0, total - len(v)))
    elif a.kind.startswith("guidefile="):
        v, _ = librosa.load(a.kind.split("=", 1)[1], sr=SR, mono=True)
        v = np.pad(v[:total], (0, max(0, total - len(v))))
    elif a.kind in ("sine", "flute"):
        v = {"sine": MG.synth_sine, "flute": MG.synth_flute}[a.kind](notes, total)
    else:
        sys.exit(f"unknown kind {a.kind}")
    # Same accompaniment samples as A0: A0's mix is c0 * (norm(v0) + 0.5 * norm(acc)). Every other lead is scaled to
    # the RMS of norm(v0) over the sung frames (loudness-matched lead) and mixed with A0's own gain c0, so
    # guide - lead part == A0 guide - A0 vocal part, sample for sample. --peak-mix restores the plain guide.py mix.
    v0, _ = librosa.load(base["vocal_stem"], sr=SR, mono=True)
    v0 = v0[int(round(t_from * SR)):][:total]
    v0 = G.norm(np.pad(v0, (0, total - len(v0))))
    c0 = 0.89 / (np.max(np.abs(v0 + 0.5 * G.norm(acc))) + 1e-9)
    sung = np.zeros(total, bool)
    for on, off, _ in notes:
        sung[int(on * SR):int(off * SR)] = True
    lead = G.norm(v)
    if a.kind != "recon" and not a.peak_mix:
        lead = lead * np.sqrt(np.mean(v0[sung] ** 2) / (np.mean(lead[sung] ** 2) + 1e-12))
    mix = G.norm(lead + 0.5 * G.norm(acc)) if a.peak_mix else c0 * (lead + 0.5 * G.norm(acc))
    peak = float(np.max(np.abs(mix)))
    if peak > 0.999:
        sys.exit(f"mix clips (peak {peak:.3f}); lower the lead")
    v = lead
    audio = out / f"{a.name}_guide.flac"
    sf.write(audio, np.stack([mix, mix], 1).astype(np.float32), SR)
    sf.write(out / f"{a.name}_lead.flac", (c0 * v).astype(np.float32), SR)   # lead part exactly as in the mix
    smid = out / f"{a.name}_score_sung.mid"
    shutil.copy2(sung_mid, smid)
    meta = {"name": a.name, "base": a.base, "kind": a.kind, "lines": 0, "bpm": base["bpm"], "keyscale": base["keyscale"],
            "seconds": total / SR, "audio": str(audio), "score_midi": str(smid), "n_notes": len(notes),
            "first_note_s": notes[0][0], "vocal_median": float(np.median([p for *_, p in notes])),
            "accompaniment": base["accompaniment"], "shift_s": t_from,
            "mix": "peak" if a.peak_mix else "A0 gain, lead RMS-matched to A0 vocal on sung frames", "mix_gain": c0,
            "peak": peak}
    (out / f"{a.name}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("name", "kind", "seconds", "n_notes", "first_note_s")}))


if __name__ == "__main__":
    main()
