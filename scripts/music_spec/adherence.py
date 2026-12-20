"""How faithfully a rendered vocal follows its song spec, per phrase: the take-selection and comping check.

Sung pitch (librosa pYIN on the separated vocal stem) is aligned to the spec melody with DTW, then:
  - pitch: share of aligned frames where both sing and the sung pitch is within 50 cents of the spec,
    after one global transposition (the renderer may sing the line in another octave or key);
  - coverage: share of the spec's sung time where the vocal is voiced;
  - timing: median |sung time - spec time| after a linear fit (tempo drift and offset removed), seconds.
Per lyric line the same three numbers are reported, so takes can be compared phrase by phrase (comping).

Usage:
    python -m scripts.music_spec.adherence DRAFT.abc VOCAL.wav [VOCAL2.wav ...] --out RESULT.json
Several vocals = several takes of the same draft: the report adds the best take and the per-phrase picks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

from .spec import load_draft

SR = 22050
HOP = 512
FPS = SR / HOP


def spec_track(spec) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame spec pitch (MIDI, nan = rest) and lyric-line index (-1 = rest)."""
    end = max(spec.seconds(n.onset + n.dur) for n in spec.notes)
    n = int(end * FPS) + 1
    pitch = np.full(n, np.nan)
    line = np.full(n, -1)
    for note in spec.notes:
        a, b = int(spec.seconds(note.onset) * FPS), int(spec.seconds(note.onset + note.dur) * FPS)
        pitch[a:b] = note.pitch
        line[a:b] = note.line
    return pitch, line


def sung_track(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    f0, voiced, _ = librosa.pyin(y, fmin=80, fmax=1100, sr=SR, hop_length=HOP)
    midi = librosa.hz_to_midi(f0)
    midi[~voiced] = np.nan
    return midi


def wrap(d: np.ndarray) -> np.ndarray:
    """Pitch distance ignoring octave, in semitones (0..6)."""
    m = np.mod(d, 12.0)
    return np.minimum(m, 12.0 - m)


def align(ref: np.ndarray, sung: np.ndarray) -> np.ndarray:
    rv, sv = ~np.isnan(ref), ~np.isnan(sung)
    r, s = np.nan_to_num(ref)[:, None], np.nan_to_num(sung)[None, :]
    cost = np.where(rv[:, None] & sv[None, :], np.minimum(wrap(r - s), 3.0), 0.0)
    cost = np.where(rv[:, None] ^ sv[None, :], 1.5, cost)
    _, wp = librosa.sequence.dtw(C=cost, backtrack=True)
    return wp[::-1]  # (ref frame, sung frame) pairs in time order


def measure(spec, ref, line, sung) -> dict:
    wp = align(ref, sung)
    i, j = wp[:, 0], wp[:, 1]
    both = ~np.isnan(ref[i]) & ~np.isnan(sung[j])
    diff = sung[j][both] - ref[i][both]
    shift = float(np.round(np.median(diff))) if both.any() else 0.0
    ok = np.zeros(len(wp), bool)
    ok[both] = np.abs(diff - shift) <= 0.5
    octave_free = np.zeros(len(wp), bool)
    octave_free[both] = wrap(diff - shift) <= 0.5
    fit = np.polyfit(i / FPS, j / FPS, 1) if len(wp) > 1 else (1.0, 0.0)
    resid = np.abs(j / FPS - np.polyval(fit, i / FPS))

    def stats(mask):
        sung_ref = mask & ~np.isnan(ref[i])
        return {"pitch": round(float(ok[mask & both].mean()) if (mask & both).any() else 0.0, 3),
                "pitch_octave_free": round(float(octave_free[mask & both].mean()) if (mask & both).any() else 0.0, 3),
                "coverage": round(float((~np.isnan(sung[j]))[sung_ref].mean()) if sung_ref.any() else 0.0, 3),
                "timing_s": round(float(np.median(resid[mask])) if mask.any() else 0.0, 3)}

    out = {"shift_semitones": shift, "tempo_ratio": round(float(fit[0]), 3), **stats(np.ones(len(wp), bool))}
    out["lines"] = {int(k): stats(line[i] == k) for k in sorted(set(line[line >= 0].tolist()))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("vocals", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = load_draft(a.draft)
    ref, line = spec_track(spec)
    takes = {Path(v).name: measure(spec, ref, line, sung_track(Path(v))) for v in a.vocals}
    report = {"draft": a.draft, "takes": takes}
    if len(takes) > 1:
        score = lambda m: m["pitch"] * m["coverage"]
        report["best_take"] = max(takes, key=lambda t: score(takes[t]))
        lines = next(iter(takes.values()))["lines"]
        report["comp"] = {k: max(takes, key=lambda t: score(takes[t]["lines"].get(k, {"pitch": 0, "coverage": 0})))
                          for k in lines}
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for t, m in takes.items():
        print(f"{t:36s} pitch={m['pitch']:.2f} (octave-free {m['pitch_octave_free']:.2f}) coverage={m['coverage']:.2f} "
              f"timing={m['timing_s']:.2f}s shift={m['shift_semitones']:+.0f} tempo={m['tempo_ratio']:.2f}")
    if "best_take" in report:
        print("best take:", report["best_take"], "| comp:", report["comp"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
