# Copied unchanged from exp_output/guide_pitch_p1/scripts/summarize_takes.py (archive-relative paths; RU used here).
"""Per-arm tables for the ACE takes: harness medians (kappa, recall, skipped lines, ringing, failed gates), the
pitch-motion probe on each take's separated vocal and the guide-leak copy check, plus picks (ace_*_cover picks.py
rule). Baseline rows = the existing K=2 production-cell takes (ace_en_cover / ace_ru_cover harness JSONs), same seeds.
Usage: python summarize_takes.py LANG ARM [ARM ...]  -> results/takes_<LANG>.md, results/picks_<LANG>.json
"""
import json, re, statistics as st, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
lang, arms = sys.argv[1], sys.argv[2:]
b = "v3b_en_r1f" if lang == "en" else "v3b_ru_c1f"
cell_tail = "en_plain_capA_dry_cs1.00_ns2" if lang == "en" else "ru_acute_capA_dry_cs1.00_ns2"
base_dir = A.parent / ("ace_en_cover" if lang == "en" else "ace_ru_cover") / "results/harness"
SEEDS = [1, 2, 3, 4]

def pm_table():
    t = {}
    for f in (A / "results").glob("take_pitch_motion_*.txt"):
        for ln in f.read_text().splitlines():
            m = re.match(r"(\S+)\s+\S+\s+runs=\s*(\d+) in-note std cents med=\s*([\d.]+).*share>0.5: ([\d.]+)", ln)
            if m:
                t[m.group(1)] = (float(m.group(3)), float(m.group(4)))
    return t

def leak():
    p = A / "results/guide_leak.json"
    return json.loads(p.read_text()) if p.exists() else {}

PM, LK = pm_table(), leak()
rows, out = [], {}
for arm in ["base"] + arms:
    d = base_dir if arm == "base" else A / "results/harness"
    cell = f"{b}_full_{cell_tail}" if arm == "base" else f"{b}_{arm}_full_{cell_tail}"
    takes = []
    for s in SEEDS:
        f = d / f"{cell}_s{s}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text()); D = j["dims"]; ch = j["gates"]["checks"]
        lab = f"{cell}_s{s}"
        takes.append({"label": lab, "seed": s, "kappa": D["melody"]["dtw_kappa"], "recall": D["intelligibility"]["word_recall"],
                      "skipped": D["completeness"]["skipped_lines"],
                      "ring": next((v.get("value") for k, v in ch.items() if "ring" in k), None),
                      "failed_gate": [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]],
                      "failed_provisional": [k for k, v in ch.items() if v["tier"] == "provisional" and not v["pass"]],
                      "pm": PM.get(lab), "leak": LK.get(lab), "leak_vs_base_guide": LK.get(lab + "_vsbase")})
    takes.sort(key=lambda x: (x["skipped"] > 0, len(x["failed_gate"]), x["kappa"] < 0.5, len(x["failed_provisional"]),
                              -x["kappa"], -x["recall"]))
    out[arm] = takes
    if not takes:
        continue
    med = lambda k: round(st.median([t[k] for t in takes]), 3)
    pms = [t["pm"] for t in takes if t["pm"]]
    lks = [t["leak"] for t in takes if t["leak"]]
    pm_s = (f"{st.median([p[0] for p in pms]):.1f} | {st.median([p[1] for p in pms]):.2f} | " if pms else "- | - | ")
    lk_s = (f"{st.median([l['voc_sim'] for l in lks]):.3f} | {st.median([l['voc_mfcc_dist'] for l in lks]):.1f} | "
            if lks else "- | - | ")
    rings = [t["ring"] for t in takes if t["ring"] is not None]
    rows.append(f"| {arm} | {len(takes)} | {med('kappa')} ({min(t['kappa'] for t in takes):.2f}-{max(t['kappa'] for t in takes):.2f}) | "
                f"{med('recall')} | {','.join(str(t['skipped']) for t in sorted(takes, key=lambda t: t['seed']))} | "
                f"{st.median(rings) if rings else float('nan'):.1f} | " + pm_s + lk_s)
    fg = {}
    for t in takes:
        for k in t["failed_gate"] + t["failed_provisional"]:
            fg[k] = fg.get(k, 0) + 1
    rows[-1] += ", ".join(f"{k} {v}" for k, v in sorted(fg.items(), key=lambda kv: -kv[1])) + " |"
hdr = ("| arm | n | kappa (min-max) | recall | skipped per seed 1-4 | ring dB | take in-note cents | take vib share | "
       "vocal sim to own guide | vocal MFCC dist to own guide | failed gates (takes) |\n|---|---|---|---|---|---|---|---|---|---|---|")
(A / f"results/takes_{lang}.md").write_text(hdr + "\n" + "\n".join(rows) + "\n")
(A / f"results/picks_{lang}.json").write_text(json.dumps(out, indent=1))
print(hdr); print("\n".join(rows))
for arm, ts in out.items():
    if ts:
        print(arm, "pick:", ts[0]["label"], ts[0]["kappa"], ts[0]["recall"], ts[0]["skipped"], ts[0]["failed_gate"], ts[0]["failed_provisional"])
