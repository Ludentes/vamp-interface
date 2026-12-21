"""(Copied from exp_output/ace_ru_cover; only the groups changed: G4 = this spike's takes in results/harness,
E4 = the RU spike's K=2 main-song JSONs copied to results/ref_e4, ranked separately and then together.)
Rank the full-song RU takes per song: GigaAM skipped lines == 0 first, then fewest failed validated gates
(the final_v3 rule: gate tier), then kappa >= 0.5, then fewest failed provisional gates, then kappa, then recall.
Writes results/picks.json and prints the top 6 per song. Usage: python picks.py"""
import json, glob
from pathlib import Path
A = Path(__file__).resolve().parents[1]
out = {}
GROUPS = (("g4", ["results/harness/v3_ru_s1_t67_full_*"]), ("e4_ref", ["results/ref_e4/v3_ru_s1_full_*"]),
          ("both", ["results/harness/v3_ru_s1_t67_full_*", "results/ref_e4/v3_ru_s1_full_*"]))
for song, pats in GROUPS:
    rows = []
    for f in [f for pat in pats for f in glob.glob(str(A / f"{pat}.json"))]:
        if "_l8_" in f:
            continue
        d = json.load(open(f)); D = d["dims"]; ch = d["gates"]["checks"]
        gate = [k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]]
        prov = [k for k, v in ch.items() if v["tier"] == "provisional" and not v["pass"]]
        sk = D["completeness"]["skipped_lines"]
        k = D["melody"]["dtw_kappa"]; r = D["intelligibility"]["word_recall"]
        rows.append({"label": d["label"], "audio": d["file"], "skipped": sk, "kappa": k, "recall": r,
                     "failed_gate": gate, "failed_provisional": prov,
                     "songeval": (D.get("aesthetics") or {}).get("songeval", {}).get("mean")})
    rows.sort(key=lambda x: (x["skipped"] > 0, len(x["failed_gate"]), x["kappa"] < 0.5, len(x["failed_provisional"]),
                             -x["kappa"], -x["recall"]))
    out[song] = rows
    print(f"## {song}")
    for x in rows[:6]:
        print(x["label"], x["skipped"], x["kappa"], x["recall"], x["failed_gate"], x["failed_provisional"], x["songeval"])
(A / "results/picks.json").write_text(json.dumps({s: r for s, r in out.items()}, indent=1))
