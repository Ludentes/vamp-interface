"""Print the comparison doc's markdown tables from scorer results, so the doc is regenerated, not retyped.

Usage: python -m scripts.music_spec.report_tables LABEL=RESULT.json[,RESULT.json] ...
Prints a pool summary table (means over passing drafts) and an every-draft table.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

GROUPS = ("text", "melody", "rhythm", "harmony")


def load(files: str) -> list[dict]:
    out, seen = [], set()
    for f in files.split(","):
        for r in json.loads(Path(f).read_text(encoding="utf-8"))["results"]:
            if r["name"] not in seen:
                seen.add(r["name"])
                out.append(r)
    return out


def main(argv=None) -> int:
    pools = [a.rsplit("=", 1) for a in (argv or sys.argv[1:])]
    print("| Pool | Pass | Mean length | " + " | ".join(GROUPS) + " | key_drift (held out) |")
    print("|---" * (len(GROUPS) + 4) + "|")
    rows = []
    for label, files in pools:
        res = load(files)
        ok = [r for r in res if r["pass"]]
        mean = lambda xs: f"{statistics.mean(xs):.2f}" if xs else "–"
        secs = f"{statistics.mean(r['seconds'] for r in ok):.0f} s" if ok else "–"
        print(f"| {label} | {len(ok)}/{len(res)} | {secs} | "
              + " | ".join(mean([r["means"][g] for r in ok]) for g in GROUPS)
              + f" | {mean([r['held_out']['key_drift'] for r in ok])} |")
        rows += [(label, r) for r in res]
    print()
    print("| Pool | Draft | Gates | Key | BPM | Bars | Seconds | Shift | " + " | ".join(GROUPS) + " | key_drift |")
    print("|---" * (len(GROUPS) + 9) + "|")
    for label, r in rows:
        if "seconds" not in r:
            fail = "; ".join(f"{k}: {v}" for k, v in r["gates"].items() if v)
            print(f"| {label} | {r['name']} | FAIL ({fail[:60]}) |" + " – |" * (len(GROUPS) + 6))
            continue
        g = [k.split("_")[0] for k, v in r["gates"].items() if v]
        m = r["means"]
        text = f"{m['text']:.2f}" if r["pass"] else "–"
        print(f"| {label} | {r['name']} | {'pass' if r['pass'] else 'FAIL ' + ', '.join(g)} | {r['key']} | {r['bpm']} | "
              f"{r['bars']} | {r['seconds']} | {r['transpose_to_range']} | {text} | "
              + " | ".join(f"{m[k]:.2f}" for k in GROUPS[1:]) + f" | {r['held_out']['key_drift']:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
