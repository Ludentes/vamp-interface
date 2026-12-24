"""Rank the takes of one song: skipped lines, then the product name, then holes in the sound, then failed gates (tier "gate"),
then lost words, then notes right. The ear decides last; this only says which take to play first.

    bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.rank HARNESS_DIR 'bl_new_s*.json' --name умку,умке --end SECONDS

--end: end of the last sung note. Needs results of bench 1.5 or later."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

HOP_S, HOLE_DB, HOLE_FRAMES, SKIP_S = 0.05, 34.0, 3, 2.0


def dropouts(x: np.ndarray, sr: int, end_s: float) -> int:
    """Holes of at least 0.15 s, 34 dB under the 85th percentile level, from 2 s to end_s (diagnosis_recall/dropouts.py)."""
    h = int(HOP_S * sr)
    n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    low, count, run = db < np.percentile(db, 85) - HOLE_DB, 0, 0
    for i in range(int(SKIP_S / HOP_S), min(n, int(end_s / HOP_S))):
        run = run + 1 if low[i] else 0
        count += run == HOLE_FRAMES
    return count


def rank(results: list[dict], name: list[str]) -> list[dict]:
    """results: bench results of takes of one song, each with a "dropouts" count added. Best first."""
    rows = []
    for r in results:
        d = r["dims"]
        if "notes_right" not in d["melody"] or "lost_words" not in d["intelligibility"]:
            raise ValueError(f"{r['label']}: made before bench 1.5, score it again")
        q = d["intelligibility"]
        lost = Counter(q["lost_words"]) - Counter(q["same_sound_words"])
        failed = [k for k, c in r["gates"]["checks"].items() if c["tier"] == "gate" and not c["pass"]]
        rows.append({"label": r["label"], "skipped": d["completeness"]["skipped_lines"], "name_lost": sum(lost[w] for w in name),
                     "dropouts": r["dropouts"], "failed": failed, "lost": sorted(lost.elements()), "notes_right": d["melody"]["notes_right"] or 0.0})
    return sorted(rows, key=lambda x: (x["skipped"], x["name_lost"], x["dropouts"], len(x["failed"]), len(x["lost"]), -x["notes_right"]))


def main() -> None:
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("pattern")
    ap.add_argument("--name", default="", help="spellings of the product name in the lyrics, with commas")
    ap.add_argument("--end", type=float, required=True, help="end of the last sung note, seconds")
    a = ap.parse_args()
    rs = [json.loads(p.read_text()) for p in sorted(Path(a.dir).glob(a.pattern))]
    for r in rs:
        x, sr = sf.read(r["file"], always_2d=True)
        r["dropouts"] = dropouts(x.mean(1), sr, a.end)
    print("| take | skipped | name lost | holes | failed gates | notes right | lost words |\n|---|---|---|---|---|---|---|")
    for x in rank(rs, [w for w in a.name.lower().split(",") if w]):
        print(f"| {x['label']} | {x['skipped']} | {x['name_lost']} | {x['dropouts']} | {', '.join(x['failed']) or '-'} | {x['notes_right']:.3f} | {' '.join(x['lost']) or '-'} |")


if __name__ == "__main__":
    main()
