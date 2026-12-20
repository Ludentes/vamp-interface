"""Demo approval gate: a blind listening pack of plain-tone previews, then a record of what a person approved.

A studio does not produce a song nobody has approved as a demo. Here the demo is the spec itself,
heard as plain tones (render_preview.py); `yue2_render.py` refuses a draft that is not approved,
unless it is run explicitly as an unapproved experiment.

Usage:
    python -m scripts.music_spec.listening_pack build DRAFT.abc ... [--name PACK] [--seed 0]
        -> exp_output/song_spec/listening/<PACK>/L01.wav ... (shuffled), ratings.csv to fill in;
           the key (which file is which draft) goes to listening/_keys/<PACK>.json, outside the pack folder
           Every preview is moved to the same median vocal pitch and padded with silence to the same file
           length. The song's own length and form stay audible: that is part of what is judged.
    python -m scripts.music_spec.listening_pack approve [--name PACK] [--min-score 3]
        -> reads ratings.csv (approve = y/n, score 1-5, notes) and KEY.json,
           merges the decisions into data/song_spec/approvals.json

    approvals.json: {"<draft path>": {"approved": bool, "score": float, "notes": str, "pack": str, "date": str,
                                     "sha256": "<of the draft file>"}}
    An approval holds only while the draft file is unchanged (sha256); edit it and it needs a new listen.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import wave

import numpy as np
from pathlib import Path

from .render_preview import SR, render
from .spec import REPO, load_draft

PACKS = REPO / "exp_output/song_spec/listening"
APPROVALS = REPO / "data/song_spec/approvals.json"
TARGET_MEDIAN = 70  # MIDI: every preview's vocal median moves here, so register gives no hint


def draft_id(draft: Path) -> str:
    d = Path(draft).resolve()
    return str(d.relative_to(REPO)) if d.is_relative_to(REPO) else str(d)


def sha256(draft: Path) -> str:
    return hashlib.sha256(Path(draft).read_bytes()).hexdigest()


def load_approvals() -> dict:
    return json.loads(APPROVALS.read_text(encoding="utf-8")) if APPROVALS.exists() else {}


def is_approved(draft: Path) -> bool:
    rec = load_approvals().get(draft_id(draft))
    return bool(rec and rec["approved"] and rec.get("sha256") == sha256(draft))


def key_path(name: str) -> Path:
    return PACKS / "_keys" / f"{name}.json"


def build(drafts: list[str], name: str, seed: int) -> Path:
    out = PACKS / name
    ratings = out / "ratings.csv"
    if ratings.exists() and any(any(c.strip() for c in row[1:]) for row in list(csv.reader(open(ratings)))[1:]):
        raise SystemExit(f"{ratings} already has ratings: run approve, or pick another --name")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("L*.wav"):
        old.unlink()
    order = [Path(d).resolve() for d in drafts]
    random.Random(seed).shuffle(order)
    key, audio = {}, {}
    for i, d in enumerate(order, 1):
        lid = f"L{i:02d}"
        spec = load_draft(d)
        shift = int(round(TARGET_MEDIAN - float(np.median([n.pitch for n in spec.notes]))))
        audio[lid] = render(spec, shift)
        key[lid] = {"draft": draft_id(d), "sha256": sha256(d)}
    length = max(len(y) for y in audio.values())
    for lid, y in audio.items():
        y = np.pad(y, (0, length - len(y)))  # same file length for all
        with wave.open(str(out / f"{lid}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((y * 32767).astype("<i2").tobytes())
    key_path(name).parent.mkdir(parents=True, exist_ok=True)
    key_path(name).write_text(json.dumps(key, indent=1), encoding="utf-8")
    with open(ratings, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "approve (y/n)", "score (1-5)", "notes"])
        for lid in key:
            w.writerow([lid, "", "", ""])
    return out


def approve(name: str, min_score: int) -> dict:
    pack = PACKS / name
    key = json.loads(key_path(name).read_text(encoding="utf-8"))
    approvals = load_approvals()
    problems: list[str] = []
    today = dt.date.today().isoformat()
    with open(pack / "ratings.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yes = row["approve (y/n)"].strip().lower()
            if not yes:
                continue  # not rated yet: no decision recorded
            try:
                if yes not in ("y", "n"):
                    raise ValueError(f"approve must be y or n, got {yes!r}")
                score = float(row["score (1-5)"])
                if not 1 <= score <= 5:
                    raise ValueError(f"score must be 1-5, got {score}")
            except ValueError as e:
                problems.append(f"{row['id']}: {e}")
                continue
            k = key[row["id"]]
            approvals[k["draft"]] = {"approved": yes == "y" and score >= min_score, "score": score,
                                     "notes": row["notes"].strip(), "pack": name, "date": today,
                                     "sha256": k["sha256"]}
    APPROVALS.write_text(json.dumps(approvals, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    for p in problems:
        print("skipped", p)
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
