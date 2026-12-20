"""Probe every take listed in a generation log and write per-take JSON + a per-variant summary.

Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/probe_all.py --log logs/gen_text.jsonl
       [--log logs/gen_cover.jsonl]
Per take: results/probe/<tag>.json. Summary: results/summary_<logstem>.json and a markdown table on stdout.
Rates count only confidently aligned words (mean char prob >= probe.CONF_MIN). "trap" = the listed trap words.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402

TRAPS = {"ru": {"умка", "экран", "огни", "звонит", "замок", "музей", "проснётся", "двери", "висит", "горе", "телефон"},
         "en": {"record", "museum", "present", "umka", "beside"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    a = ap.parse_args()
    (ARCH / "results/probe").mkdir(parents=True, exist_ok=True)
    for log in a.log:
        recs = [json.loads(l) for l in (ARCH / log).read_text().splitlines() if l.strip()]
        recs = [r for r in recs if r.get("status") == "success"]
        seen = {}
        for r in recs:
            seen[r["tag"]] = r
        agg = defaultdict(lambda: defaultdict(int))
        per_word = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for tag, r in seen.items():
            out = ARCH / "results/probe" / f"{tag}.json"
            if out.exists():
                res = json.loads(out.read_text())
            else:
                lyr = r.get("probe_lyrics") or str(ARCH / f"lyrics/stress_test.{r['lang']}.txt")
                res = probe.probe_file(ARCH / "audio" / r["audio"], lyr)
                out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            aas = ARCH / "aas" / f"{tag}.json"
            cov = json.loads(aas.read_text()).get("line_coverage_mean") if aas.exists() else None
            key = (r["lang"], r["variant"])
            g = agg[key]
            g["takes"] += 1
            g["words"] += res["n_words"]
            for w in res["words"]:
                if w["low_conf"]:
                    continue
                ok = w["pred_combo"] == w["stress"]
                g["conf"] += 1
                g["ok"] += ok
                g["ok_dur"] += w["pred_dur"] == w["stress"]
                if w["word"] in TRAPS[r["lang"]]:
                    g["trap"] += 1
                    g["trap_ok"] += ok
                pw = per_word[key][f"{w['word']}#{w['line']}"]
                pw[0] += ok
                pw[1] += 1
            if cov is not None:
                g["cov_x1000"] += int(1000 * cov)
                g["cov_n"] += 1
            print(tag, f"{sum(1 for w in res['words'] if not w['low_conf'])}/{res['n_words']}",
                  res["correct_combo"], flush=True)
        rows = []
        for (lang, var), g in sorted(agg.items()):
            rows.append({"lang": lang, "variant": var, "takes": g["takes"], "words": g["words"], "conf": g["conf"],
                         "rate": round(g["ok"] / g["conf"], 3) if g["conf"] else None,
                         "rate_dur": round(g["ok_dur"] / g["conf"], 3) if g["conf"] else None,
                         "trap_n": g["trap"], "trap_rate": round(g["trap_ok"] / g["trap"], 3) if g["trap"] else None,
                         "aas_line_cov": round(g["cov_x1000"] / g["cov_n"] / 1000, 3) if g["cov_n"] else None,
                         "per_word": {k: v for k, v in sorted(per_word[(lang, var)].items())}})
        (ARCH / "results" / f"summary_{Path(log).stem}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print("| lang | variant | takes | conf words / all | stress-correct (combo) | (dur only) | trap words | trap correct | AAS line cov |")
        print("|---|---|---|---|---|---|---|---|---|")
        for x in rows:
            print(f"| {x['lang']} | {x['variant']} | {x['takes']} | {x['conf']}/{x['words']} | {x['rate']} | {x['rate_dur']} | "
                  f"{x['trap_n']} | {x['trap_rate']} | {x['aas_line_cov']} |")


if __name__ == "__main__":
    main()
