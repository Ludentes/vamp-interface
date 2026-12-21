"""Probe: is ACE's melody loss in the covers a register floor? Per score note, the share of its frames the take sings
within 50 cents (exact pitch) and within 50 cents mod 12 (any octave), after the harness's whole-song global offset
(pitch.melody, no warp); then pooled by the note's MIDI pitch, per group of takes.

Usage (harness env): bash scripts/music_eval/uvrun.sh python exp_output/ace_en_cover/probes/note_register.py ROWS.csv OUT.json
ROWS.csv columns: group,label,audio,score   (score = breath-free score MIDI on the take's time origin)
Prints one table: group x pitch -> exact / any-octave hit rate and note count. f0 and separation as the harness.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "exp_output/ace_en_cover/probes"))
from scripts.music_eval import pitch as P  # noqa: E402
from line_melody import f0_of  # noqa: E402
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
from render_guides import midi_notes  # noqa: E402


def note_hits(f0, notes):
    m = P.melody(f0, notes)
    off, k = m.get("global_offset_s", 0.0), m.get("transpose_st", 0)
    vm = 69 + 12 * np.log2(f0 / 440.0)
    out = []
    for a, b, p in notes:
        i0, i1 = int((a + off) / P.HOP_S), int((b + off) / P.HOP_S)
        seg = vm[max(0, i0):max(0, i1)]
        if len(seg) == 0:
            continue
        d = seg - (p + k)
        exact = np.nanmean(np.where(np.isnan(d), 0, np.abs(d) < 0.5))
        octv = np.nanmean(np.where(np.isnan(d), 0, np.abs((d + 6) % 12 - 6) < 0.5))
        sung = float(np.mean(~np.isnan(seg)))
        med = float(np.nanmedian(seg)) if sung > 0 else None
        out.append({"pitch": p, "exact": float(exact), "octave": float(octv), "voiced": sung, "sung_median": med})
    return out, m


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    res = defaultdict(lambda: defaultdict(list))
    per_take = {}
    for r in rows:
        hits, m = note_hits(f0_of(r["audio"]), midi_notes(r["score"]))
        per_take[r["label"]] = {"group": r["group"], "kappa": m.get("dtw_kappa"), "notes": hits}
        for h in hits:
            res[r["group"]][h["pitch"]].append(h)
        print(r["label"], m.get("dtw_kappa"), flush=True)
    table = {}
    for g, by in res.items():
        table[g] = {}
        for p in sorted(by):
            hs = by[p]
            sm = [h["sung_median"] for h in hs if h["sung_median"] is not None]
            table[g][p] = {"n": len(hs), "exact": round(float(np.mean([h["exact"] for h in hs])), 3),
                           "octave": round(float(np.mean([h["octave"] for h in hs])), 3),
                           "sung_median": round(float(np.median(sm)), 1) if sm else None}
    Path(sys.argv[2]).write_text(json.dumps({"table": table, "takes": per_take}, indent=1))
    pitches = sorted({p for g in table for p in table[g]})
    print("| group | " + " | ".join(str(p) for p in pitches) + " |")
    print("|---|" + "---|" * len(pitches))
    for g in table:
        print(f"| {g} | " + " | ".join(
            f"{table[g][p]['exact']:.2f} ({table[g][p]['n']})" if p in table[g] else "-" for p in pitches) + " |")


if __name__ == "__main__":
    main()
