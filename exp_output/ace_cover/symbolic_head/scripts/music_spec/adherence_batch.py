"""Adherence of every rendered take to its own spec, with a wrong-spec control.

For each render (exp_output/song_spec/render/<tag>_<draft>.meta.json with a separated vocal in stems/),
score the vocal against its own draft and against every other rendered draft of the same language.
The own-spec score is what the take achieved; the wrong-spec scores show what chance alignment gives
(the same singer, style and tempo range, but another melody). A take follows its spec only as far as
its own score beats the control.

Usage:
    python -m scripts.music_spec.adherence_batch [--out exp_output/song_spec/adherence/batch.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .adherence import measure, spec_track, sung_track
from .spec import REPO, load_draft

RENDER = REPO / "exp_output/song_spec/render"


def takes() -> list[dict]:
    out = []
    for meta in sorted(RENDER.glob("*.meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        name = meta.name[: -len(".meta.json")]
        stem = sorted((RENDER / "stems").glob(f"{name}_(vocals)*.wav"))
        if m.get("status") == "success" and stem:
            out.append({"take": name, "tag": m["tag"], "seed": m["seed"], "draft": m["draft"],
                        "lang": Path(m["draft"]).stem.split("_")[0], "vocal": stem[0]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "exp_output/song_spec/adherence/batch.json"))
    a = ap.parse_args(argv)
    tk = takes()
    drafts = sorted({t["draft"] for t in tk})
    tracks = {d: spec_track(load_draft(REPO / d)) for d in drafts}
    rows = []
    for t in tk:
        sung = sung_track(t["vocal"])
        own = measure(*tracks[t["draft"]], sung)
        ctrl = [measure(*tracks[d], sung)["sung_right"] for d in drafts
                if d != t["draft"] and Path(d).stem.split("_")[0] == t["lang"]]
        rows.append({**{k: v for k, v in t.items() if k != "vocal"}, "vocal": str(t["vocal"].relative_to(REPO)),
                     "own": own, "control_sung_right": round(float(np.mean(ctrl)), 3) if ctrl else None,
                     "control_max": round(float(np.max(ctrl)), 3) if ctrl else None})
        print(f"{t['take']:24s} own={own['sung_right']:.2f} (pitch {own['pitch']:.2f} cov {own['coverage']:.2f} "
              f"timing {own['timing_s']}s) control={rows[-1]['control_sung_right']} max={rows[-1]['control_max']}",
              flush=True)
    by_draft = defaultdict(list)
    for r in rows:
        by_draft[r["draft"]].append(r)
    picks = {d: max(rs, key=lambda r: r["own"]["sung_right"])["take"] for d, rs in by_draft.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"takes": rows, "best_take_per_draft": picks}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
