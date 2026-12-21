"""P2 layer for the "pexp 100 + vibrato" arm: randomised OpenUtau note vibrato on the held notes of a USTX that
already carries the pitch model's PITD curve (the pexp 100 arm's openutau/vocal.ustx).

Vibrato must come after "Load rendered pitch": OpenUtau computes PITD relative to the base pitch, which includes note
vibrato, so vibrato set before the load would be cancelled by it. Set after, it adds on top of the model's line.
Per held note (duration >= MIN_TICKS): rate 5.0-6.0 Hz, depth (peak, cents) 20 +-20 %, vibrato over the last 70 % of
the note, fade-in 40 % and fade-out 15 % of the vibrato, random phase. Targets from Saitou 2009 (extent 41-57 cents
peak-to-peak for trained amateurs, rate 4.8-6.3 Hz); OpenUtau's depth is the sine amplitude (UNote.cs Evaluate).
Only the single-line `vibrato: {...}` entries of those notes are rewritten; everything else is kept byte for byte.
Usage: python add_vibrato.py IN.ustx OUT.ustx [--seed 0] [--min-ticks 480] [--depth 24]
"""
import argparse
import json
import random
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min-ticks", type=int, default=480)
ap.add_argument("--depth", type=float, default=20.0)
a = ap.parse_args()
rng = random.Random(a.seed)
lines = Path(a.inp).read_text(encoding="utf-8").split("\n")
dur, lyric, n_held, n_notes, log = None, None, 0, 0, []
for i, ln in enumerate(lines):
    ml = re.match(r"^\s*lyric: (.*?)\s*$", ln)
    if ml:
        lyric = ml.group(1).strip("'\"")
    m = re.match(r"^\s*(?:- )?duration: (\d+)\s*$", ln)
    if m:
        dur = int(m.group(1))
        continue
    if re.match(r"^\s*vibrato: \{.*\}\s*$", ln) and dur is not None:
        n_notes += 1
        if dur >= a.min_ticks and lyric not in ("AP", "SP", "br", "-"):
            rate = rng.uniform(5.0, 6.0)
            depth = a.depth * rng.uniform(0.8, 1.2)
            shift = rng.uniform(0, 100)
            ind = ln[:len(ln) - len(ln.lstrip())]
            lines[i] = (f"{ind}vibrato: {{length: 70, period: {1000 / rate:.1f}, depth: {depth:.1f}, in: 40, out: 15, "
                        f"shift: {shift:.1f}, drift: 0, vol_link: 0}}")
            n_held += 1
            log.append({"line": i, "lyric": lyric, "dur_ticks": dur, "rate_hz": round(rate, 2), "depth_cents": round(depth, 1)})
        dur = None
Path(a.out).write_text("\n".join(lines), encoding="utf-8")
Path(a.out).with_suffix(".vibrato.json").write_text(json.dumps({"notes": n_notes, "held": n_held, "rows": log}, indent=1))
print(f"{n_held} of {n_notes} notes given vibrato")
