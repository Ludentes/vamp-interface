"""Cell medians over harness JSONs: cell = label without _s<seed>. Usage: python cells.py DIR [GLOB]"""
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
d = Path(sys.argv[1]); pat = sys.argv[2] if len(sys.argv) > 2 else "*"
cells = defaultdict(list)
for f in sorted(d.glob(f"{pat}.json")):
    j = json.loads(f.read_text())
    if "dims" not in j:
        continue
    D = j["dims"]; m = D.get("melody", {}); c = D.get("completeness", {})
    cells[re.sub(r"_s\d+$", "", j["label"])].append((D["intelligibility"]["word_recall"], m.get("dtw_kappa"),
        m.get("pitch_acc_50c"), m.get("onset_f1_100ms"), c.get("skipped_lines"), D["register"].get("f0_median_midi"),
        D["timbre"].get("peak_ringing_db"),
        (D.get("aesthetics") or {}).get("songeval", {}).get("mean"), (D.get("aesthetics") or {}).get("audiobox", {}).get("PQ"),
        D["start"].get("first_vocal_s"), D["structure"].get("longest_vocal_gap_s"), len(j["gates"]["failed"])))
med = lambda xs: round(st.median([x for x in xs if x is not None]), 3) if any(x is not None for x in xs) else "-"
print("| cell | n | recall | kappa | kappa min-max | pacc | onsetF1 | skipped (per take) | f0 med | ring dB | songeval | PQ | first s | gap s | n failed |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in cells.items():
    z = list(zip(*v)); ks = [x for x in z[1] if x is not None]
    print(f"| {k} | {len(v)} | {med(z[0])} | {med(z[1])} | {min(ks) if ks else '-'}-{max(ks) if ks else '-'} | "
          f"{med(z[2])} | {med(z[3])} | {','.join(str(x) for x in z[4])} | {med(z[5])} | {med(z[6])} | {med(z[7])} | {med(z[8])} | {med(z[9])} | {med(z[10])} | {med(z[11])} |")
