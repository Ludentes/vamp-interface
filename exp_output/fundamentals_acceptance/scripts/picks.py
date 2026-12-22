"""Rank the covers of one song (rule of exp_output/ace_ru_cover/scripts/picks.py as used in the electro-swing run):
skipped lines == 0 first, then fewest failed validated gates, kappa >= 0.5, fewest failed provisional gates, then note
hits (kappa stays a floor), then recall. Ranked separately within K=2 and K=3 and over all takes.
Usage: COVER_ARCH=exp_output/fundamentals_acceptance/<song>/cover python picks.py   -> results/picks.json + table"""
import glob, json, os
from pathlib import Path
R = Path(os.environ["COVER_ARCH"]) / "results"
def load(p):
    p = Path(p); return json.loads(p.read_text()) if p.exists() else {}
hits, leak = {}, {}
for f in sorted(glob.glob(str(R / "note_hits*.json"))):
    hits.update(load(f))
for f in sorted(glob.glob(str(R / "leak*.json"))):
    leak.update(load(f))
sw = load(R / "swing_takes.json")
rows = []
for f in glob.glob(str(R / "harness/cov_*.json")):
    d = json.load(open(f)); D = d["dims"]; ch = d["gates"]["checks"]; lab = d["label"]
    lk = leak.get(lab, {}) if isinstance(leak, dict) else {}
    rows.append({"label": lab, "K": 3 if "_k3_" in lab else 2, "audio": d["file"],
                 "skipped": D["completeness"]["skipped_lines"], "kappa": round(D["melody"]["dtw_kappa"], 3),
                 "note_hits": (hits.get(lab) or {}).get("hit_share"), "recall": round(D["intelligibility"]["word_recall"], 3),
                 "ring_db": round(D["timbre"]["peak_ringing_db"], 1), "swing": (sw.get(lab) or {}).get("ratio"),
                 "voc_mfcc": lk.get("voc_mfcc_dist"), "acc_sim": lk.get("acc_sim"),
                 "failed_gate": [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]],
                 "failed_provisional": [k for k, v in ch.items() if v["tier"] == "provisional" and not v["pass"]]})
key = lambda x: (x["skipped"] > 0, len(x["failed_gate"]), x["kappa"] < 0.5, len(x["failed_provisional"]), -(x["note_hits"] or 0), -x["recall"], x["skipped"])
rows.sort(key=key)
(R / "picks.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print("| rank | take | skipped | kappa | note hits | recall | ring dB | swing | MFCC to guide | failed gate / provisional |")
print("|---|---|---|---|---|---|---|---|---|---|")
for i, x in enumerate(rows, 1):
    print(f"| {i} | {x['label']} | {x['skipped']} | {x['kappa']} | {x['note_hits']} | {x['recall']} | {x['ring_db']} | {x['swing']} | {x['voc_mfcc']} | {','.join(x['failed_gate'])} / {','.join(x['failed_provisional'])} |")
for K in (2, 3):
    r = [x for x in rows if x["K"] == K]
    print(f"K={K}: best {r[0]['label']}")
