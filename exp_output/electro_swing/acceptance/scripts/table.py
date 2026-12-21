"""Per-take table from the harness JSONs (+ note hits and timing probe JSONs when given).
Usage: python table.py GLOB [--hits HITS.json ...] [--timing TIMING.json ...]"""
import json, glob, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
pat = sys.argv[1]
extra = {}
for i, x in enumerate(sys.argv):
    if x in ("--hits", "--timing"):
        for f in sys.argv[i + 1:]:
            if f.startswith("--"):
                break
            for k, v in json.load(open(f)).items():
                extra.setdefault(k, {}).update(v if x == "--timing" else {"hits": v["hit_share"]})
print("| take | kappa | note hits | recall | skipped | ring dB | swing mix | push kept | failed gates (gate/prov) |")
print("|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(A / "results/harness" / f"{pat}.json"))):
    d = json.load(open(f)); D = d["dims"]; ch = d["gates"]["checks"]
    g = [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]]
    p = [k for k, v in ch.items() if v["tier"] == "provisional" and not v["pass"]]
    e = extra.get(d["label"], {})
    ring = round(D["timbre"]["peak_ringing_db"], 1)
    sw = (e.get("swing_mix") or {}).get("ratio")
    print(f"| {d['label']} | {D['melody']['dtw_kappa']:.3f} | {e.get('hits', '')} | {D['intelligibility']['word_recall']:.3f} | "
          f"{D['completeness']['skipped_lines']} | {ring} | {sw if sw is not None else ''} | {e.get('push_kept', '')} | {','.join(g)} / {','.join(p)} |")
