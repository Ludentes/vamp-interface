"""Build the scoring manifest for every render in exp_output/ace_pauses/audio/songs (plus the two old references),
run score.py on it (caller runs: uvrun.sh python -I score.py --batch logs/manifest_all.jsonl), and tabulate.

  python3 score_all.py manifest   -> logs/manifest_all.jsonl
  python3 score_all.py table      -> results/songs.csv, results/by_duration.md (per lang x duration medians, gate pass rate)

Gap gate v1 (set after scoring the old reference, before the sweep was tabulated), on Whisper word times:
  vocal intro (first Whisper word) <= 15 s, longest vocal gap <= 9 s (a 2-bar fill at 66 bpm is 7.3 s),
  longest mix silence <= 2 s, vocal tail <= 12 s.
Gap gate v2 (used for the picks): same thresholds, but intro/gap/tail come from the Demucs vocal stem
(vocal_activity.py, sep_* keys) because Whisper drops 5-10 hallucinated windows per RU song, which fakes
intros and gaps. Whisper-word numbers stay in the table as a cross-check.
Pick: highest AAS dit_score among renders that pass the gate and have no line with AAS coverage < 0.5.
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"
GATE = {"sep_voc_first_s": 15.0, "sep_voc_longest_gap_s": 9.0, "mix_longest_gap_s": 2.0, "sep_voc_tail_s": 12.0}


def passes(r):
    if r.get("sep_voc_first_s") is None:
        return False
    return all(r[k] <= v for k, v in GATE.items())


def manifest():
    rows = []
    for f in sorted((A / "audio/songs").glob("*.flac")):
        tag = re.sub(r"_\d{5}_?$", "", f.stem)
        lang = tag.split("_")[1]
        suffix = tag[len(f"umka_{lang}"):].rsplit("_s", 1)[0]
        rows.append({"audio": str(f), "lyrics": str(A / f"scripts/workflows/lyrics_umka_{lang}{suffix}.txt"),
                     "lang": lang, "aas": str(A / f"aas/{tag}.json"), "out": str(A / f"results/score/{tag}.json")})
    (A / "logs/manifest_all.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(len(rows), "songs")


def table():
    rows = []
    for f in sorted((A / "results/score").glob("*.json")):
        r = json.loads(f.read_text())
        tag = f.stem
        m = re.match(r"(?:ref_)?umka_(en|ru)(.*)_s(\d+)(?:_120s)?$", tag)
        lang, variant, seed = m.group(1), m.group(2) or "_v1_d120_ref", int(m.group(3))
        d = re.search(r"_d(\d+)", variant)
        rows.append({"tag": tag, "lang": lang, "variant": variant, "seconds": int(d.group(1)) if d else 120,
                     "seed": seed, "pass_gate": passes(r),
                     **{k: r.get(k) for k in ("dit_score", "line_coverage_mean", "line_coverage_min", "lines_low_cov",
                                              "recall", "cer", "sep_voc_first_s", "sep_voc_longest_gap_s", "sep_voc_tail_s",
                                              "sep_voc_active_s", "voc_first_s", "voc_longest_gap_s", "voc_gap_total_s",
                                              "voc_tail_s", "mix_longest_gap_s", "mix_gap_total_s", "mix_intro_s",
                                              "mix_tail_s", "windows_dropped")}})
    with open(A / "results/songs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = ["| lang | variant | n | gate pass | median dit | median recall | median vocal intro s (stem) | median longest vocal gap s (stem) | median longest silence s | median vocal tail s | Whisper intro / gap (cross-check) | lines < 0.5 cov (total) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["lang"], r["variant"]), []).append(r)
    med = lambda xs: round(st.median([x for x in xs if x is not None]), 3) if any(x is not None for x in xs) else None
    for (lang, var), g in sorted(groups.items()):
        out.append(f"| {lang} | {var} | {len(g)} | {sum(r['pass_gate'] for r in g)} | {med([r['dit_score'] for r in g])} | "
                   f"{med([r['recall'] for r in g])} | {med([r['sep_voc_first_s'] for r in g])} | "
                   f"{med([r['sep_voc_longest_gap_s'] for r in g])} | {med([r['mix_longest_gap_s'] for r in g])} | "
                   f"{med([r['sep_voc_tail_s'] for r in g])} | {med([r['voc_first_s'] for r in g])} / {med([r['voc_longest_gap_s'] for r in g])} | {sum((r['lines_low_cov'] or 0) for r in g)} |")
    out.append("")
    out.append("Gate passers, best first by dit_score (no line under 0.5 AAS coverage):")
    out.append("")
    out.append("| tag | dit | cov min | recall | vocal intro | longest vocal gap | longest silence | vocal tail | vocal active s |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    ok = [r for r in rows if r["pass_gate"] and (r["lines_low_cov"] or 0) == 0]
    for r in sorted(ok, key=lambda r: (r["lang"], -(r["dit_score"] or 0))):
        out.append(f"| {r['tag']} | {r['dit_score']} | {r['line_coverage_min']} | {r['recall']} | {r['sep_voc_first_s']} | "
                   f"{r['sep_voc_longest_gap_s']} | {r['mix_longest_gap_s']} | {r['sep_voc_tail_s']} | {r['sep_voc_active_s']} |")
    (A / "results/by_duration.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"manifest": manifest, "table": table}[sys.argv[1]]()
