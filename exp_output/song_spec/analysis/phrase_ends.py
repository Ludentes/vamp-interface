"""Phrase endings of the rated winners: what each lyric line ends on, against Kirill's blind scores.

Per line-final note: scale degree (1-7, relative to the tonic), whether the chord under it is the tonic
chord (I/i) or the dominant (V), its length in beats and in seconds, the rest after it, metric weight.
Also: median note length, share of notes under 0.4 s, and how the song itself ends.
Run: uv run --no-project --with numpy --with pronouncing python -I exp_output/song_spec/analysis/phrase_ends.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from scripts.music_spec.spec import load_draft  # noqa: E402

SCORES = {"L01": 3, "L02": 4.5, "L03": 4, "L04": 3, "L05": 5, "L06": 4.5, "L07": 5, "L08": 5}
key = json.loads((REPO / "exp_output/song_spec/listening/_keys/winners-2026-12-20.json").read_text())
MAJ = {0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7}
MIN = {0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7, 11: 7}
rows = []
for lid, rec in sorted(key.items()):
    s = load_draft(REPO / rec["draft"])
    deg = MIN if s.minor else MAJ
    lines = s.line_notes()
    ends = []
    for k in sorted(lines):
        n = lines[k][-1]
        nxt = [m.onset for m in s.notes if m.onset > n.onset]
        rest = (min(nxt) - (n.onset + n.dur)) if nxt else None
        c = s.chord_at(n.onset)
        rel = (c.root - s.tonic) % 12 if c else None
        func = "T" if rel == 0 else "D" if rel == 7 else "other"
        ends.append({"line": k, "degree": deg.get((n.pitch - s.tonic) % 12, "chromatic"), "chord": c.symbol if c else None,
                     "func": func, "beats": round(n.dur / s.beat_length(s.bar_at(n.onset)[2]), 2),
                     "sec": round(s.seconds(n.dur), 2), "rest_after_q": rest, "weight": round(s.metric_weight(n.onset), 2)})
    durs = np.array([s.seconds(n.dur) for n in s.notes])
    last = s.notes[-1]
    rows.append({"id": lid, "draft": rec["draft"], "score": SCORES[lid], "key": s.key, "bpm": s.bpm,
                 "median_note_s": round(float(np.median(durs)), 2), "share_notes_under_0.4s": round(float((durs < 0.4).mean()), 2),
                 "ends_on_1": round(np.mean([e["degree"] == 1 for e in ends]), 2),
                 "ends_on_T_or_D_chord": round(np.mean([e["func"] in "TD" for e in ends]), 2),
                 "mean_final_note_s": round(float(np.mean([e["sec"] for e in ends])), 2),
                 "song_end": {"degree": ends[-1]["degree"], "chord": ends[-1]["chord"], "sec": ends[-1]["sec"]},
                 "line_ends": ends})
out = REPO / "exp_output/song_spec/analysis/phrase_ends.json"
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print(f"{'id':4} {'score':5} {'draft':32} key  bpm med_s short end1 T/D finS  song_end")
for r in sorted(rows, key=lambda r: -r["score"]):
    e = r["song_end"]
    print(f"{r['id']:4} {r['score']:<5} {r['draft'][21:]:32} {r['key']:4} {r['bpm']:3} {r['median_note_s']:5} {r['share_notes_under_0.4s']:5} "
          f"{r['ends_on_1']:4} {r['ends_on_T_or_D_chord']:4} {r['mean_final_note_s']:4}  deg {e['degree']} on {e['chord']} {e['sec']}s")
