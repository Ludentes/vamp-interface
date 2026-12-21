"""Pre-flight probe q4 (F12, follows q3): can test_rank_equivalent_to_music21 pass as written? For every meter the
plan names (the five old ones with today's Spec.metric_weight rule, the six grouped ones with the spec's group
rule), compare our weights with music21 beatStrength on two grids: sixteenths (1/4 quarter) and the plan's
1/12-quarter grid. Pairs are classified: inversions (ours a<b, theirs a>b), ours_splits_tie (ours a<b, theirs a==b),
theirs_splits_tie (theirs a<b, ours a==b). Strict rank equivalence = all three empty.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/preflight_probes/q4_rank_equivalence_grids.py"""
import json, pathlib, importlib.util
from fractions import Fraction as F
spec = importlib.util.spec_from_file_location("q3", pathlib.Path(__file__).with_name("q3_meter_groups.py"))
# reuse q3's helpers without re-running its main block: copy the functions by exec of the defs only
src = pathlib.Path(__file__).with_name("q3_meter_groups.py").read_text().split("out = {}")[0]
ns = {}; exec(compile(src, "q3_defs", "exec"), ns)
m21_grid, legacy, group_rule = ns["m21_grid"], ns["legacy"], ns["group_rule"]

def classify(ours, theirs):
    inv = ours_split = theirs_split = 0
    for a in ours:
        for b in ours:
            if ours[a] < ours[b] and theirs[a] > theirs[b]: inv += 1
            elif ours[a] < ours[b] and theirs[a] == theirs[b]: ours_split += 1
            elif theirs[a] < theirs[b] and ours[a] == ours[b]: theirs_split += 1
    return {"inversions": inv, "ours_splits_tie": ours_split, "theirs_splits_tie": theirs_split}

out = {}
cases = [(t, None) for t in ("2/4", "3/4", "4/4", "6/8", "12/8")] + [
    ("3+2/4", (3, 2)), ("2+3/4", (2, 3)), ("2+2+3/8", (2, 2, 3)), ("3+2+2/8", (3, 2, 2)), ("4+3/4", (4, 3)), ("2+2+2+3/8", (2, 2, 2, 3))]
for ts_text, groups in cases:
    d = int(ts_text.split("/")[1])
    row = {}
    for gname, step in (("sixteenths", F(1, 4)), ("twelfths", F(1, 12))):
        theirs, _ = m21_grid(ts_text, step)
        if groups is None:
            n = int(ts_text.split("/")[0]); ours = {p: legacy(n, d, p) for p in theirs}
        else:
            ours = {p: group_rule(groups, d, p) for p in theirs}
        row[gname] = classify(ours, theirs)
        if gname == "twelfths":
            row["m21_levels_twelfths"] = sorted(set(theirs.values()), reverse=True)
    out[ts_text] = row
    print(ts_text, row)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
