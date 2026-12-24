"""Stricter wrong-tune check: the bench may search its own best time shift and key for each shuffled score.
Reads the pitch lines cached by calibrate_notes.py.  bash scripts/music_eval/uvrun.sh python scripts/number_guide/calibrate_realigned.py OUT.json"""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts/number_guide"))
from calibrate_notes import C, jobs            # noqa: E402
from scripts.music_eval import pitch as P      # noqa: E402
from scripts.music_eval.audio import sha256    # noqa: E402


def work(j):
    g, n, audio, score = j
    f, N = np.load(C / f"{sha256(audio)[:16]}.npy"), P.read_midi_notes(score)
    rng = np.random.default_rng(7)
    out = []
    for _ in range(5):
        m = P.melody(f, [(a, b, int(q)) for (a, b, _), q in zip(N, rng.permutation([p for *_, p in N]))])
        out.append(m["notes_right"])
    return f"{g}/{n}", out


if __name__ == "__main__":
    with get_context("spawn").Pool(6) as p:
        r = dict(p.map(work, jobs(), chunksize=1))
    allv = sorted(x for v in r.values() for x in v)
    s = {"trials": len(allv), "median": float(np.median(allv)), "highest": allv[-1]}
    Path(sys.argv[1]).write_text(json.dumps({"summary": s, "takes": r}, indent=1))
    print(s)
