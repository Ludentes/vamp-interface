"""Demo approval gate: a blind listening pack of sung previews, then a record of what a person approved.

A studio does not produce a song nobody has approved as a demo. Here the demo is the spec itself,
heard as plain tones (render_preview.py); `yue2_render.py` refuses a draft that is not approved,
unless it is run explicitly as an unapproved experiment.

Usage:
    python -m scripts.music_spec.listening_pack build DRAFT.abc ... [--name PACK] [--seed 0]
        -> exp_output/song_spec/listening/<PACK>/L01.wav ... (shuffled), ratings.csv to fill in;
           the key (which file is which draft) goes to listening/_keys/<PACK>.json, outside the pack folder
           Every preview is sung (render_preview.py) and moved to the same median vocal pitch. Files keep
           their own length (no silent padding). ratings.csv also asks, per song: does it end finished,
           could you hum a line after one listen, and which line felt most unfinished.
    python -m scripts.music_spec.listening_pack approve [--name PACK] [--min-score 3]
        -> reads ratings.csv (approve = y/n, score 1-5, notes) and KEY.json,
           merges the decisions into data/song_spec/approvals.json

    approvals.json: {"<draft path>": {"approved": bool, "score": float, "notes": str, "pack": str, "date": str,
                                     "sha256": "<of the draft file>"}}
    An approval holds only while the draft file is unchanged (sha256); edit it and it needs a new listen.
    The latest pack's decision is the record; ratings from earlier packs move into its "history" list.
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
    for lid, y in audio.items():
        # no padding to a common length: the 2026-12-20 pack padded every file to the longest, and the
        # listener heard the silent tail as a defect of the song; song length now leaks, which is minor
        with wave.open(str(out / f"{lid}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((y * 32767).astype("<i2").tobytes())
    key_path(name).parent.mkdir(parents=True, exist_ok=True)
    key_path(name).write_text(json.dumps(key, indent=1), encoding="utf-8")
    with open(ratings, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "approve (y/n)", "score (1-5)", "ends finished (y/n)",
                    "hum a line after one listen (y/n)", "most unfinished line (number or -)", "notes"])
        for lid in key:
            w.writerow([lid, "", "", "", "", "", ""])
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
            if not yes and not row["score (1-5)"].strip():
                continue  # not rated yet: no decision recorded
            yes = yes or "n"  # scored but not marked y: Kirill leaves approve empty for "no"
            try:
                if yes not in ("y", "n"):
                    raise ValueError(f"approve must be y or n, got {yes!r}")
                score = float(row["score (1-5)"].strip().replace(",", "."))  # "4,5" is a decimal comma
                if not 1 <= score <= 5:
                    raise ValueError(f"score must be 1-5, got {score}")
            except ValueError as e:
                problems.append(f"{row['id']}: {e}")
                continue
            k = key[row["id"]]
            old = approvals.get(k["draft"])
            history = (old or {}).pop("history", []) if old else []
            if old and old.get("pack") != name:
                history.append(old)  # an earlier listen of the same draft is kept, not overwritten
            approvals[k["draft"]] = {"history": history} if history else {}
            approvals[k["draft"]] |= {"approved": yes == "y" and score >= min_score, "score": score,
                                     "notes": row["notes"].strip(), "pack": name, "date": today,
                                     "sha256": k["sha256"]}
            # the per-song questions a non-musician answers reliably (packs since 2026-12-20 evening)
            extra = {"ends_finished": "ends finished (y/n)", "hummable": "hum a line after one listen (y/n)",
                     "most_unfinished_line": "most unfinished line (number or -)"}
            for field_, col in extra.items():
                v = (row.get(col) or "").strip().lower()
                if not v or v == "-":
                    continue
                if field_ == "most_unfinished_line":
                    approvals[k["draft"]][field_] = v
                elif v in ("y", "n"):
                    approvals[k["draft"]][field_] = v == "y"
                else:
                    problems.append(f"{row['id']}: {col} must be y or n, got {v!r} (not stored)")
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
