"""Group results/guide_leak.json rows into a table (median per group). Groups: guide self rows and reference picks
as single rows; takes grouped by cell (label without _s<seed>); final_v3 baselines (v3_base_s*, v3b_base_s*).
Usage: python leak_summary.py results/guide_leak.json"""
import json, re, sys, statistics as st
from collections import defaultdict
d = json.load(open(sys.argv[1]))
rows = d if isinstance(d, dict) else {r["label"]: r for r in d}
g = defaultdict(list)
for lab, r in rows.items():
    g[re.sub(r"_s\d+$", "", lab)].append(r)
print("| row | n | mix sim | accompaniment sim | vocal sim | vocal MFCC distance to Awata |")
print("|---|---|---|---|---|---|")
for k, v in g.items():
    m = lambda key: round(st.median([x[key] for x in v if x.get(key) is not None]), 3)
    print(f"| {k} | {len(v)} | {m('mix_sim')} | {m('acc_sim')} | {m('voc_sim')} | {m('voc_mfcc_dist')} |")
