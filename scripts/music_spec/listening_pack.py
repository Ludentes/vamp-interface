"""Demo approval gate: a blind listening pack of plain-tone previews, then a record of what a person approved.

A studio does not produce a song nobody has approved as a demo. Here the demo is the spec itself,
heard as plain tones (render_preview.py); `yue2_render.py` refuses a draft that is not approved,
unless it is run explicitly as an unapproved experiment.

Usage:
    python -m scripts.music_spec.listening_pack build DRAFT.abc ... [--name PACK] [--seed 0]
        -> exp_output/song_spec/listening/<PACK>/L01.wav ... (shuffled), ratings.csv to fill in,
           KEY.json (which file is which draft; gitignored until the ratings are in)
    python -m scripts.music_spec.listening_pack approve [--name PACK] [--min-score 3]
        -> reads ratings.csv (approve = y/n, score 1-5, notes) and KEY.json,
           merges the decisions into data/song_spec/approvals.json

    approvals.json: {"<draft path>": {"approved": bool, "score": int, "notes": str, "pack": str, "date": str}}
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import wave
from pathlib import Path

from .render_preview import SR, render
from .score_spec import score
from .spec import REPO, load_draft

PACKS = REPO / "exp_output/song_spec/listening"
APPROVALS = REPO / "data/song_spec/approvals.json"


def load_approvals() -> dict:
    return json.loads(APPROVALS.read_text(encoding="utf-8")) if APPROVALS.exists() else {}


def is_approved(draft: Path) -> bool:
    rec = load_approvals().get(str(draft.resolve().relative_to(REPO)))
    return bool(rec and rec["approved"])


def build(drafts: list[str], name: str, seed: int) -> Path:
    out = PACKS / name
    out.mkdir(parents=True, exist_ok=True)
    order = [Path(d).resolve() for d in drafts]
    random.Random(seed).shuffle(order)
    key = {}
    for i, d in enumerate(order, 1):
        lid = f"L{i:02d}"
        spec = load_draft(d)
        y = render(spec, score(spec).get("transpose_to_range", 0))  # same register for all: register gives no hint
        with wave.open(str(out / f"{lid}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((y * 32767).astype("<i2").tobytes())
        key[lid] = str(d.relative_to(REPO))
    (out / "KEY.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    with open(out / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "approve (y/n)", "score (1-5)", "notes"])
        for lid in key:
            w.writerow([lid, "", "", ""])
    return out


def approve(name: str, min_score: int) -> dict:
    pack = PACKS / name
    key = json.loads((pack / "KEY.json").read_text(encoding="utf-8"))
    approvals = load_approvals()
    today = dt.date.today().isoformat()
    with open(pack / "ratings.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yes = row["approve (y/n)"].strip().lower()
            if yes not in ("y", "n"):
                continue  # not rated yet: no decision recorded
            score = int(row["score (1-5)"] or 0)
            approvals[key[row["id"]]] = {"approved": yes == "y" and score >= min_score, "score": score,
                                         "notes": row["notes"].strip(), "pack": name, "date": today}
    APPROVALS.write_text(json.dumps(approvals, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    return approvals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("drafts", nargs="+")
    b.add_argument("--name", default="demo")
    b.add_argument("--seed", type=int, default=0)
    a_ = sub.add_parser("approve")
    a_.add_argument("--name", default="demo")
    a_.add_argument("--min-score", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(build(a.drafts, a.name, a.seed))
    else:
        rec = approve(a.name, a.min_score)
        print(f"{sum(r['approved'] for r in rec.values())} approved of {len(rec)} decided")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
