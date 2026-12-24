"""Which words fail in most takes of a song? They are the ones to rewrite, or to check by ear first when they only look lost.

    bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.word_report HARNESS_DIR [name pattern]

Reads the bench's result files; results from before 1.5 are compared again from their stored texts."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from .sounds import compare
from .textnorm import marked_lines


def report(results: list[dict]) -> dict:
    """results: bench results of takes of ONE song. Counts are takes, not places: a word lost twice in a take counts once."""
    lost, looks = Counter(), Counter()
    for r in results:
        q = r["dims"]["intelligibility"]
        c = q if "lost_words" in q else compare(marked_lines(r["lyrics"]), q["asr"][q["primary"]]["hyp"].split(), r["lang"])
        real = Counter(c["lost_words"]) - Counter(c["same_sound_words"])
        lost.update(set(real))
        looks.update(set(c["same_sound_words"]))
    n = len(results)
    return {"takes": n, "lost_in_most": {w: k for w, k in lost.most_common() if k > n / 2},
            "only_written_differently": dict(looks.most_common())}


def main() -> None:
    d, pat = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "*.json"
    songs: dict[str, list] = {}
    for p in sorted(d.glob(pat)):
        r = json.loads(p.read_text())
        if isinstance(r, dict) and r.get("lyrics") and "intelligibility" in r.get("dims", {}):
            songs.setdefault(r["lyrics"], []).append(r)
    for lyr, rs in songs.items():
        x = report(rs)
        print(f"{Path(lyr).name}: {x['takes']} takes")
        print("  lost in most takes:", ", ".join(f"{w} {k}" for w, k in x["lost_in_most"].items()) or "none")
        print("  only written differently (check by ear):", ", ".join(f"{w} {k}" for w, k in x["only_written_differently"].items()) or "none")


if __name__ == "__main__":
    main()
