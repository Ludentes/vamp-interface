"""Pre-flight probe q3 (F12): music21 beatStrength on a 1/12-quarter grid for the plan's grouped meters and the
legacy meters found in tracked drafts (yue2: 1/4, 3/8, 5/8, 7/8, 9/8), and whether the spec's group rule
(downbeat 1, first group start after it 0.75, other group starts 0.5, beats in groups 0.5 for /4, eighths 0.25,
else on-grid divisions 0.25, else 0.125) is rank-equivalent (same strict order both ways) to beatStrength.
Also the legacy rule (today's Spec.metric_weight) for the ungrouped meters, for comparison.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/preflight_probes/q3_meter_groups.py"""
import json, pathlib
from fractions import Fraction as F
from music21 import meter, stream, note

def m21_grid(ts_text, step=F(1, 12)):
    ts = meter.TimeSignature(ts_text); m = stream.Measure(); m.append(ts)
    bar = F(ts.barDuration.quarterLength).limit_denominator(48)
    n = int(bar / step)
    for _ in range(n):
        m.append(note.Note("C4", quarterLength=step))
    return {F(nn.offset).limit_denominator(48): nn.beatStrength for nn in m.notes}, ts

def legacy(n, d, pos):
    length = F(4 * n, d)
    if d == 8 and n % 3 == 0 and n > 3: beat = F(3, 2)
    elif d == 8: beat = F(3, 2) if n == 3 else F(1, 2)
    else: beat = F(4, d)
    nbeats = round(length / beat)
    if pos == 0: return 1.0
    if nbeats % 2 == 0 and nbeats >= 4 and pos == length / 2: return 0.75
    if (pos / beat).denominator == 1: return 0.5
    sub = beat / (3 if beat == F(3, 2) else 2)
    if (pos / sub).denominator == 1: return 0.25
    return 0.125

def group_rule(groups, d, pos):
    unit = F(4, d)
    starts, acc = [], 0
    for g in groups:
        starts.append(acc * unit); acc += g
    if pos == 0: return 1.0
    if len(starts) >= 2 and pos == starts[1]: return 0.75
    if pos in starts: return 0.5
    if d == 4 and (pos / unit).denominator == 1: return 0.5          # quarter beats inside groups
    if d == 8 and (pos / unit).denominator == 1: return 0.25         # eighth members of /8 groups
    if (pos / F(1, 2)).denominator == 1: return 0.25                 # eighth divisions in /4
    return 0.125

def rank_equiv(a, b):
    bad = [(p, q) for p in a for q in a if (a[p] < a[q]) != (b[p] < b[q])]
    return bad

out = {}
for ts_text, groups, d in [("3+2/4", (3, 2), 4), ("2+3/4", (2, 3), 4), ("2+2+3/8", (2, 2, 3), 8), ("3+2+2/8", (3, 2, 2), 8),
                           ("4+3/4", (4, 3), 4), ("2+2+2+3/8", (2, 2, 2, 3), 8)]:
    theirs, ts = m21_grid(ts_text)
    ours = {p: group_rule(groups, d, p) for p in theirs}
    bad = rank_equiv(ours, theirs)
    starts = sorted({p for p, v in theirs.items() if v >= 0.5})
    out[ts_text] = {"m21_strengths_at_group_level": {str(p): theirs[p] for p in starts},
                    "rank_equivalent": not bad, "n_bad_pairs": len(bad),
                    "first_bad": [[str(p), str(q), ours[p], ours[q], theirs[p], theirs[q]] for p, q in bad[:3]]}
    print(ts_text, out[ts_text])
for ts_text in ["1/4", "3/8", "2/8", "5/8", "7/8", "9/8", "4/8"]:
    n, d = map(int, ts_text.split("/"))
    theirs, ts = m21_grid(ts_text)
    ours = {p: legacy(n, d, p) for p in theirs}
    out[ts_text] = {"m21_default_beatSequence": str(ts.beatSequence), "legacy_beats_on": sorted(str(p) for p, v in ours.items() if v >= 0.5),
                    "legacy_rank_equivalent_to_m21": not rank_equiv(ours, theirs)}
    print(ts_text, out[ts_text])
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
