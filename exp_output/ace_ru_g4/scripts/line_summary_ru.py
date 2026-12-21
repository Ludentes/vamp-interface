"""Summarise probes/line_melody.py output per cell for the RU main song: median whole kappa, onset F1, share of lines
with kappa >= 0.5, the opening lines (1-3) median per-line kappa / voicing recall, and every GigaAM-skipped line
(the harness primary ASR) with its per-line kappa and voicing (sung or not). Adapted from ace_en_cover's
line_summary.py (hook/bridge lines replaced by opening lines; several harness dirs).
Usage: python line_summary_ru.py plots/lines/line_melody.json HARNESS_DIR [HARNESS_DIR ...]"""
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
d = json.load(open(sys.argv[1])); HS = [Path(p) for p in sys.argv[2:]]
OPEN = [0, 1, 2]
cells = defaultdict(list)
for lab, x in d.items():
    cells[re.sub(r"_s\d+$", "", lab)].append((lab, x))
md = lambda xs: round(st.median(xs), 3) if xs else "-"
print("| cell | n | whole kappa | onset F1 | voicing recall | lines >= 0.5 | per-line kappa median | opening lines 1-3 kappa / voiced |")
print("|---|---|---|---|---|---|---|---|")
for c, v in cells.items():
    L = lambda idx, k: [l[k] for _, x in v for l in x["lines"] if l["line"] in idx and l.get(k) is not None]
    print(f"| {c} | {len(v)} | {md([x['whole']['dtw_kappa'] for _, x in v])} | "
          f"{md([x['whole']['onset_f1_100ms'] for _, x in v])} | {md([x['whole']['voicing_recall'] for _, x in v])} | "
          f"{md([x['line_kappa_share_ge_0p5'] for _, x in v])} | {md([x['line_kappa_median'] for _, x in v])} | "
          f"{md(L(OPEN,'kappa'))} / {md(L(OPEN,'vrecall'))} |")
print("\nGigaAM-skipped lines and their per-line numbers (line number 1-based: kappa, voicing recall):")
for c, v in cells.items():
    for lab, x in v:
        f = next((h / f"{lab}.json" for h in HS if (h / f"{lab}.json").exists()), None)
        if f is None:
            continue
        h = json.load(open(f)); W = h["dims"]["completeness"]["by_asr"]
        asr = h["dims"]["completeness"]["primary"]
        sk = [l["line"] for l in W[asr]["lines"] if l["status"] == "skipped"]
        if sk:
            byl = {l["line"]: l for l in x["lines"]}
            print("-", lab, "; ".join(f"{i+1}: {byl.get(i,{}).get('kappa')}, {byl.get(i,{}).get('vrecall')}" for i in sk))
print("\nOpening lines per take (line 1, 2, 3: kappa / voicing recall):")
for c, v in cells.items():
    for lab, x in v:
        byl = {l["line"]: l for l in x["lines"]}
        print("-", lab, "; ".join(f"{i+1}: {byl.get(i,{}).get('kappa')} / {byl.get(i,{}).get('vrecall')}" for i in OPEN))
