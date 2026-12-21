"""Summarise probes/line_melody.py output per cell: median whole kappa, onset F1, share of lines with kappa >= 0.5,
and for the alt song the hook lines ("Umka, I'm here": 5, 7, 13, 15, 21, 23) and bridge lines (17-20): median
per-line kappa and voicing recall, plus each take's Whisper-skipped lines with their voicing (sung or not).
Usage: python line_summary.py plots/k2/line_melody.json results/harness"""
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
d = json.load(open(sys.argv[1])); H = Path(sys.argv[2])
HOOK = [4, 6, 12, 14, 20, 22]; BRIDGE = [16, 17, 18, 19]
cells = defaultdict(list)
for lab, x in d.items():
    cells[re.sub(r"_s\d+$", "", lab)].append((lab, x))
md = lambda xs: round(st.median(xs), 3) if xs else "-"
print("| cell | n | whole kappa | onset F1 | lines >= 0.5 | hook kappa / voiced | bridge kappa / voiced |")
print("|---|---|---|---|---|---|---|")
for c, v in cells.items():
    L = lambda idx, k: [l[k] for _, x in v for l in x["lines"] if l["line"] in idx and l.get(k) is not None]
    alt = c.startswith("v3b")
    print(f"| {c} | {len(v)} | {md([x['whole']['dtw_kappa'] for _, x in v])} | "
          f"{md([x['whole']['onset_f1_100ms'] for _, x in v])} | {md([x['line_kappa_share_ge_0p5'] for _, x in v])} | "
          + (f"{md(L(HOOK,'kappa'))} / {md(L(HOOK,'vrecall'))} | {md(L(BRIDGE,'kappa'))} / {md(L(BRIDGE,'vrecall'))} |" if alt else "- | - |"))
print("\nWhisper-skipped lines and their per-line numbers (line: kappa, voicing recall):")
for c, v in cells.items():
    for lab, x in v:
        f = H / f"{lab}.json"
        if not f.exists():
            continue
        h = json.load(open(f)); W = h["dims"]["completeness"]["by_asr"]
        asr = h["dims"]["completeness"]["primary"]
        sk = [l["line"] for l in W[asr]["lines"] if l["status"] == "skipped"]
        if sk:
            byl = {l["line"]: l for l in x["lines"]}
            print(lab, "; ".join(f"{i+1}: {byl.get(i,{}).get('kappa')}, {byl.get(i,{}).get('vrecall')}" for i in sk))
