"""How faithfully a rendered vocal follows its song spec, per phrase: the take-selection and comping check.

Sung pitch (librosa pYIN on the separated vocal stem) is aligned to the spec melody with DTW.
  1. The key shift is estimated before alignment: the circular cross-correlation of pitch-class
     histograms (spec vs sung) picks k in 0..11, and the alignment cost uses the shifted pitch.
     Octaves are free: the renderer may sing the line in another octave.
  2. DTW over frames, with step weights that make stalls (one frame matched to many) cost extra.
  3. Each spec frame gets one sung frame (the first on the path), and each sung frame counts for at most
     one spec frame, so a nearly silent vocal cannot cover a whole song.
Reported, overall and per lyric line:
  - coverage: share of the spec's sung frames matched to a distinct voiced sung frame;
  - pitch: of those, the share within 50 cents of the spec after the global shift (octave-free);
  - sung_right: share of the spec's sung frames both covered and in tune (the ranking number);
  - timing_s: median |sung onset - fitted onset| over note onsets after a Theil-Sen line (tempo and offset
    removed); tempo_ratio and offset_s come from that line.

Usage:
    python -m scripts.music_spec.adherence DRAFT.abc VOCAL.wav [VOCAL2.wav ...] --out RESULT.json
Several vocals = several takes of the same draft: the report adds the best take and per-phrase picks
(comping by choice; splicing phrases needs takes on one tempo map, i.e. the stem pipeline).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

from .spec import load_draft

SR = 22050
HOP = 1024
FPS = SR / HOP
VOICING_COST = 3.0  # >= the largest pitch cost, so DTW never prefers a voicing mismatch to a wrong note


def spec_track(spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame spec pitch (MIDI, nan = rest), lyric-line index (-1 = rest), note-onset frames."""
    end = max(spec.seconds(n.onset + n.dur) for n in spec.notes)
    n = int(end * FPS) + 1
    pitch = np.full(n, np.nan)
    line = np.full(n, -1)
    onsets = set()
    for note in spec.notes:
        a, b = int(spec.seconds(note.onset) * FPS), int(spec.seconds(note.onset + note.dur) * FPS)
        pitch[a:max(b, a + 1)] = note.pitch
        line[a:max(b, a + 1)] = note.line
        onsets.add(a)
    return pitch, line, np.array(sorted(onsets))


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


def pc_hist(midi: np.ndarray) -> np.ndarray:
    v = midi[~np.isnan(midi)]
    h = np.bincount(np.round(v).astype(int) % 12, minlength=12).astype(float)
    return h / max(h.sum(), 1.0)


def key_shift(ref: np.ndarray, sung: np.ndarray) -> int:
    """Pitch-class shift k (0..11) such that sung ~ ref + k."""
    hr, hs = pc_hist(ref), pc_hist(sung)
    return int(np.argmax([np.dot(np.roll(hr, k), hs) for k in range(12)]))


def align(ref: np.ndarray, sung: np.ndarray, shift: int) -> np.ndarray:
    rv, sv = ~np.isnan(ref), ~np.isnan(sung)
    r, s = np.nan_to_num(ref)[:, None] + shift, np.nan_to_num(sung)[None, :]
    cost = np.where(rv[:, None] & sv[None, :], np.minimum(wrap(r - s), VOICING_COST), 0.0)
    cost = np.where(rv[:, None] ^ sv[None, :], VOICING_COST, cost).astype(np.float32)
    _, wp = librosa.sequence.dtw(C=cost, step_sizes_sigma=np.array([[1, 1], [0, 1], [1, 0]]),
                                 weights_mul=np.array([1.0, 2.0, 2.0]), backtrack=True)
    return wp[::-1]  # (ref frame, sung frame) pairs in time order


def match(n_ref: int, wp: np.ndarray) -> np.ndarray:
    """One sung frame per spec frame (-1 = none): the first on the path; each sung frame used once."""
    m = np.full(n_ref, -1)
    used = set()
    for i, j in wp:
        if m[i] < 0 and j not in used:
            m[i] = j
            used.add(int(j))
    return m


def robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Theil-Sen slope and median intercept."""
    if len(x) == 0:
        return 1.0, 0.0
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx > 0
    slope = float(np.median((y[j] - y[i])[ok] / dx[ok])) if ok.any() else 1.0
    return slope, float(np.median(y - slope * x))


def measure(ref: np.ndarray, line: np.ndarray, onsets: np.ndarray, sung: np.ndarray) -> dict:
    shift = key_shift(ref, sung)
    m = match(len(ref), align(ref, sung, shift))
    sung_ref = ~np.isnan(ref)
    covered = sung_ref & (m >= 0)
    covered[covered] = ~np.isnan(sung[m[covered]])
    in_tune = np.zeros(len(ref), bool)
    in_tune[covered] = wrap(sung[m[covered]] - ref[covered] - shift) <= 0.5

    on = onsets[covered[onsets]] if len(onsets) else onsets   # onsets that landed on a voiced sung frame
    x, y = on / FPS, m[on] / FPS
    slope, icpt = robust_line(x, y)
    resid = np.abs(y - (slope * x + icpt))

    def stats(mask: np.ndarray) -> dict:
        n, c, t = int((mask & sung_ref).sum()), int((mask & covered).sum()), int((mask & in_tune).sum())
        r = resid[mask[on]] if len(on) else resid
        return {"coverage": round(c / n, 3) if n else 0.0, "pitch": round(t / c, 3) if c else 0.0,
                "sung_right": round(t / n, 3) if n else 0.0,
                "timing_s": round(float(np.median(r)), 3) if len(r) else None}

    out = {"shift_semitones": shift, "tempo_ratio": round(slope, 3), "offset_s": round(icpt, 2),
           **stats(np.ones(len(ref), bool))}
    out["lines"] = {int(k): stats(line == k) for k in sorted(set(line[line >= 0].tolist()))}
    return out


def report(draft: str, takes: dict) -> dict:
    out: dict = {"draft": draft, "takes": takes}
    if len(takes) > 1:
        out["best_take"] = max(takes, key=lambda t: takes[t]["sung_right"])
        lines = sorted({k for m in takes.values() for k in m["lines"]})
        if not lines:
            out["warning"] = "no lyric lines in the spec: no per-phrase comp"
        out["comp"] = {k: max(takes, key=lambda t: takes[t]["lines"].get(k, {"sung_right": -1.0})["sung_right"])
                       for k in lines}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("vocals", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ref, line, onsets = spec_track(load_draft(a.draft))
    takes = {Path(v).name: measure(ref, line, onsets, sung_track(Path(v))) for v in a.vocals}
    rep = report(a.draft, takes)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for t, m in takes.items():
        print(f"{t:44s} sung_right={m['sung_right']:.2f} pitch={m['pitch']:.2f} coverage={m['coverage']:.2f} "
              f"timing={m['timing_s']}s shift={m['shift_semitones']:+d} tempo={m['tempo_ratio']:.2f}")
    if "best_take" in rep:
        print("best take:", rep["best_take"], "| comp:", rep["comp"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
