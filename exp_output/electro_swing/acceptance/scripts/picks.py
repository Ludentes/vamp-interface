"""Rank the electro-swing covers per language (copied from exp_output/ace_en_cover/scripts/picks.py, the final_v3 rule):
skipped lines == 0 first, then fewest failed validated gates, then kappa >= 0.5, then fewest failed provisional gates,
then -- changed here -- the note-level melody check (note hits) instead of kappa, then recall. Kappa stays a floor,
not a preference: DTW kappa under-reads humanised guides (P1 listening preferred kappa 0.71 takes over 0.85), and on
this melody the guide itself reads only 0.52-0.56 (chance 0.50). Reports note hits, push kept, swing, ringing and the
guide-copy distance next to each take.
Writes results/picks.json and prints the full table per language. Usage: python picks.py"""
import glob
import json
from pathlib import Path

A = Path(__file__).resolve().parents[1]
R = A / "results"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


hits = load(R / "note_hits_cov.json")
leak = load(R / "leak_cov.json")
timing = {**load(A / "probes/out/timing_cov_plain_spike1_plain_en.json"), **load(A / "probes/out/timing_cov_plain_spike1_plain_ru.json")}
out = {}
for lang in ("en", "ru"):
    rows = []
    for f in glob.glob(str(R / "harness" / f"cov_{lang}_*.json")):
        d = json.load(open(f)); D = d["dims"]; ch = d["gates"]["checks"]
        lab = d["label"]
        gate = [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]]
        prov = [k for k, v in ch.items() if v["tier"] == "provisional" and not v["pass"]]
        t = timing.get(lab, {})
        lk = leak.get(lab, {}) if isinstance(leak, dict) else {}
        rows.append({"label": lab, "audio": d["file"], "skipped": D["completeness"]["skipped_lines"],
                     "kappa": D["melody"]["dtw_kappa"], "note_hits": hits.get(lab, {}).get("hit_share"),
                     "recall": D["intelligibility"]["word_recall"], "ring_db": round(D["timbre"]["peak_ringing_db"], 1),
                     "push_kept": t.get("push_kept"), "swing_mix": (t.get("swing_mix") or {}).get("ratio"),
                     "voc_mfcc": lk.get("voc_mfcc_dist"), "failed_gate": gate, "failed_provisional": prov,
                     "songeval": (D.get("aesthetics") or {}).get("songeval", {}).get("mean")})
    rows.sort(key=lambda x: (x["skipped"] > 0, len(x["failed_gate"]), x["kappa"] < 0.5, len(x["failed_provisional"]),
                             -(x["note_hits"] or 0), -x["recall"]))
    out[lang] = rows
    print(f"## {lang}")
    print("| rank | take | skipped | kappa | note hits | recall | ring dB | push kept | swing | MFCC to guide | failed gate / provisional |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(rows, 1):
        print(f"| {i} | {x['label']} | {x['skipped']} | {x['kappa']:.3f} | {x['note_hits']} | {x['recall']:.3f} | {x['ring_db']} | "
              f"{x['push_kept']} | {x['swing_mix']} | {x['voc_mfcc']} | {','.join(x['failed_gate'])} / {','.join(x['failed_provisional'])} |")
(R / "picks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
