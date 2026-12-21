"""Per-cell medians over harness JSONs, with the columns the EN report needs (cells.py plus start level, longest gap,
failed gates by name and count, per-take skipped lines). cell = label without _s<seed>.
Usage: python cells_en.py DIR [GLOB ...]   (several globs allowed; markdown table on stdout)"""
import json, re, sys, statistics as st
from collections import defaultdict, Counter
from pathlib import Path
d = Path(sys.argv[1]); pats = sys.argv[2:] or ["*"]
cells = defaultdict(list)
for pat in pats:
    for f in sorted(d.glob(f"{pat}.json")):
        j = json.loads(f.read_text())
        if "dims" not in j:
            continue
        D = j["dims"]; m = D.get("melody", {}); a = D.get("aesthetics") or {}
        cells[re.sub(r"_s\d+$", "", j["label"])].append(dict(
            recall=D["intelligibility"]["word_recall"], kappa=m.get("dtw_kappa"), pacc=m.get("pitch_acc_50c"),
            skipped=D["completeness"]["skipped_lines"], ring=D["timbre"].get("peak_ringing_db"),
            first=D["start"].get("first_vocal_s"), gap=D["structure"].get("longest_vocal_gap_s"),
            start=D["start"].get("start_mix_rel_db_40"), f0=D["register"].get("f0_median_midi"),
            se=(a.get("songeval") or {}).get("mean"), pq=(a.get("audiobox") or {}).get("PQ"),
            failed=j["gates"]["failed"]))
def med(v, k):
    xs = [x[k] for x in v if x[k] is not None]
    return round(st.median(xs), 3) if xs else "-"
print("| cell | n | kappa (min-max) | recall | skipped per take | ring dB | first s | gap s | start dB | f0 | SongEval | PQ | failed gates (takes) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in cells.items():
    ks = [x["kappa"] for x in v if x["kappa"] is not None]
    fc = Counter(g for x in v for g in x["failed"])
    fails = ", ".join(f"{g} {n}" for g, n in fc.most_common())
    print(f"| {k} | {len(v)} | {med(v,'kappa')} ({min(ks):.2f}-{max(ks):.2f}) | {med(v,'recall')} | "
          f"{','.join(str(x['skipped']) for x in v)} | {med(v,'ring')} | {med(v,'first')} | {med(v,'gap')} | "
          f"{med(v,'start')} | {med(v,'f0')} | {med(v,'se')} | {med(v,'pq')} | {fails} |")
