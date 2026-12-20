"""Spike: do our drafts' own melodic phrase boundaries (LBDM, Cambouropoulos 1997, as in AMADS) fall at the
lyric line ends, as real songs' do, or inside the lines ("a collection of words")?

For every song: LBDM boundary strength before each note. Measures:
- line_start_vs_inside: mean strength at line starts / mean strength at other notes (higher = the melody
  itself marks the lines);
- top_k_precision: of the K strongest boundaries (K = number of line starts), the share that are line starts;
- inside_strong: share of notes inside lines whose strength exceeds the median line-start strength.
Reference: Essen folk songs (phrase = notated line) from music21, onsets rebuilt from note lengths plus
the rest after each phrase (rests inside a phrase are lost: a small bias towards fewer inside boundaries).
Run: uv run --no-project --python 3.12 --with music21 --with numpy --with scipy --with pronouncing \
       python -I exp_output/song_spec/spike_lbdm/lbdm_lines.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scipy.stats import spearmanr  # noqa: E402

from scripts.music_spec.spec import load_draft  # noqa: E402


def lbdm(pitches, onsets, durs):
    """LBDM (Cambouropoulos 1997), transcribed line for line from AMADS amads/melody/boundary.py (MIT,
    v1.4.0): AMADS's own function sets the strengths on copies returned by get_sorted_notes(), so its
    result is lost (all None, checked 2026-12-20). Returns the boundary strength before each note."""
    p, o, d = (np.asarray(x, float) for x in (pitches, onsets, durs))
    pp = np.abs(np.diff(p))
    po = np.diff(o)
    pr = np.maximum(0, o[1:] - (o[:-1] + d[:-1]))

    def degrees(x):
        r = list(np.abs(x[1:] - x[:-1]) / (1e-6 + x[1:] + x[:-1]))
        return r + [0]

    def strengths(x, deg):
        ds = [0] + [a + b for a, b in zip(deg, deg[1:])]
        st = [a * b for a, b in zip(x, ds)]
        m = max(st)
        return [v / m for v in st] if m > 0.1 else st

    sp, so, sr = strengths(pp, degrees(pp)), strengths(po, degrees(po)), strengths(pr, degrees(pr))
    return np.array([1.0] + [0.25 * a + 0.5 * b + 0.25 * c for a, b, c in zip(sp, so, sr)])


def measures(strength, starts):
    starts = np.asarray(starts, bool)
    starts[0] = False  # the first note is always 1 by definition
    inside = ~starts
    inside[0] = False
    k = int(starts.sum())
    top = np.argsort(-strength)[:k]
    return {"line_start_vs_inside": float(strength[starts].mean() / (strength[inside].mean() + 1e-9)),
            "top_k_precision": float(np.mean(starts[top])),
            "inside_strong": float(np.mean(strength[inside] > np.median(strength[starts])))}


def drafts():
    pack = "winners-2026-12-20"
    key = json.loads((REPO / f"exp_output/song_spec/listening/_keys/{pack}.json").read_text())
    rows = {r["id"]: r for r in csv.DictReader(open(REPO / f"exp_output/song_spec/listening/{pack}/ratings.csv"))}
    out = []
    for lid, rec in sorted(key.items()):
        spec = load_draft(REPO / rec["draft"])
        ns = sorted(spec.notes, key=lambda n: n.onset)
        st = lbdm([n.pitch for n in ns], [n.onset for n in ns], [n.dur for n in ns])
        starts = [i > 0 and n.line != ns[i - 1].line for i, n in enumerate(ns)]
        # word starts inside lines, from the syllable structure, for "breaks at every word"
        out.append({"id": lid, "draft": rec["draft"], "rating": float(rows[lid]["score (1-5)"]),
                    **measures(st, starts)})
    return out


def essen(limit=400):
    from scripts.music_spec.phrase_corpus import essen as gen
    out = []
    for song in gen(limit):
        p, o, d, starts, t = [], [], [], [], 0.0
        for ph in song.phrases:
            for j, n in enumerate(ph.notes):
                p.append(n.midi); o.append(t); d.append(n.beats); starts.append(j == 0 and bool(p[:-1]))
                t += n.beats
            t += max(ph.rest_after, 0.0)
        if len(song.phrases) >= 3:
            out.append(measures(lbdm(p, o, d), starts))
    return out


if __name__ == "__main__":
    D = drafts()
    E = essen()
    keys = ["line_start_vs_inside", "top_k_precision", "inside_strong"]
    print(f"Essen (n={len(E)}): " + "  ".join(f"{k} median {np.median([e[k] for e in E]):.2f} "
                                               f"[p10 {np.percentile([e[k] for e in E], 10):.2f}]" for k in keys))
    for r in D:
        pct = {k: 100 * np.mean([e[k] <= r[k] for e in E]) for k in keys}
        print(f"{r['id']} {r['draft']:32s} rating {r['rating']:.1f}  " +
              "  ".join(f"{k} {r[k]:.2f} ({pct[k]:.0f}%ile)" for k in keys))
    for k in keys:
        rho, pv = spearmanr([r[k] for r in D], [r["rating"] for r in D])
        print(f"spearman {k} vs rating: {rho:+.2f} (p {pv:.2f}, n=8)")
    (Path(__file__).parent / "lbdm_lines.json").write_text(json.dumps({"drafts": D, "essen_n": len(E),
        "essen_medians": {k: float(np.median([e[k] for e in E])) for k in keys}}, indent=1))
