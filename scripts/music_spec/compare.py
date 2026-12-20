"""Compare two pools of song-spec drafts (e.g. author drafts vs YuE2 drafts).

Reads the scorer's JSON for each pool plus the drafts themselves, and reports:
  - per-pool score distributions (gate pass rate, mean/max of each group score),
  - within-pool diversity and between-pool similarity with the YuE2 report's agreement
    metrics (appendix D.1): melody edit similarity over interval sequences, chord edit
    similarity over root+triad labels relative to the tonic, rhythm F1 over inter-onset intervals (tolerance min(0.125, 0.25 d) beats).

Usage: python -m scripts.music_spec.compare --pool NAME=RESULT.json[,RESULT.json] ... --out OUT.json
Drafts are found next to the results' names: data/song_spec/drafts/<pool dir>/<name>.abc, given
by --drafts NAME=DIR.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

from .score_spec import edit_sim
from .spec import load_draft

GROUPS = ("text", "melody", "rhythm", "harmony")


def intervals(spec) -> list[int]:
    ps = [n.pitch for n in spec.notes]
    return [b - a for a, b in zip(ps, ps[1:])]


def chord_labels(spec) -> list[str]:
    """Root+triad labels relative to the draft's tonic (scale degree in semitones), so drafts in
    different keys compare by function; the YuE2 report compares absolute labels because it
    scores a transcription against its own source in the same key."""
    out = []
    for c in spec.chords:
        lab = f"{(c.root - spec.tonic) % 12}{c.triad.lstrip('0123456789')}"
        if not out or out[-1] != lab:
            out.append(lab)
    return out


def ioi_f1(a, b) -> float:
    """Rhythm agreement as in the YuE2 report D.1: consecutive inter-onset intervals (quarters),
    matched in order one-to-one (LCS), a match when |x - y| <= min(0.125, 0.25 * x).
    Symmetric by using the smaller of the two tolerances; unaffected by a leading pickup offset."""
    ia = [y.onset - x.onset for x, y in zip(a.notes, a.notes[1:])]
    ib = [y.onset - x.onset for x, y in zip(b.notes, b.notes[1:])]
    if not ia or not ib:
        return 0.0
    ok = lambda x, y: abs(x - y) <= min(0.125, 0.25 * x, 0.25 * y) + 1e-9
    prev = [0] * (len(ib) + 1)
    for x in ia:
        cur = [0]
        for j, y in enumerate(ib, 1):
            cur.append(prev[j - 1] + 1 if ok(x, y) else max(prev[j], cur[j - 1]))
        prev = cur
    hit = prev[-1]
    p, r = hit / len(ib), hit / len(ia)
    return 2 * p * r / (p + r) if p + r else 0.0


def similarity(a, b) -> dict[str, float]:
    return {"melody": round(edit_sim(intervals(a), intervals(b)), 3),
            "chords": round(edit_sim(chord_labels(a), chord_labels(b)), 3),
            "rhythm_f1": round(ioi_f1(a, b), 3)}


def mean_sim(pairs) -> dict[str, float]:
    sims = [similarity(a, b) for a, b in pairs]
    if not sims:
        return {}
    return {k: round(statistics.mean(s[k] for s in sims), 3) for k in sims[0]}


def summary(results: list[dict]) -> dict:
    passed = [r for r in results if r["pass"]]
    out = {"n": len(results), "pass": len(passed),
           "seconds_mean": round(statistics.mean(r["seconds"] for r in results if "seconds" in r), 1)
           if any("seconds" in r for r in results) else None}
    for g in GROUPS:
        vals = [r["means"][g] for r in passed]
        out[g] = {"mean": round(statistics.mean(vals), 3), "max": round(max(vals), 3)} if vals else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True, help="NAME=results.json[,results.json]")
    ap.add_argument("--drafts", action="append", required=True, help="NAME=draft dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dirs = dict(x.split("=", 1) for x in a.drafts)
    pools: dict[str, dict] = {}
    for item in a.pool:
        name, files = item.split("=", 1)
        results, winners = [], []
        for f in files.split(","):
            d = json.loads(Path(f).read_text(encoding="utf-8"))
            seen = {r["name"] for r in results}
            results += [r for r in d["results"] if r["name"] not in seen]  # overlapping files: count once
            if d["selection"].get("winner"):
                winners.append(d["selection"]["winner"])
        specs = {r["name"]: load_draft(Path(dirs[name]) / f"{r['name']}.abc") for r in results if r["pass"]}
        pools[name] = {"results": results, "winners": winners, "specs": specs}

    report: dict = {"pools": {}, "between": {}}
    for name, p in pools.items():
        by_lang: dict[str, list] = {}
        for n, s in p["specs"].items():
            by_lang.setdefault(n.split("_")[0], []).append(s)
        report["pools"][name] = {
            "summary": summary(p["results"]),
            "winners": p["winners"],
            "within_pool_similarity": {lang: mean_sim(itertools.combinations(ss, 2)) for lang, ss in by_lang.items()},
        }
    names = list(pools)
    for x, y in itertools.combinations(names, 2):
        for wx in pools[x]["winners"]:
            for wy in pools[y]["winners"]:
                if wx.split("_")[0] == wy.split("_")[0]:
                    report["between"][f"{x}:{wx} vs {y}:{wy}"] = similarity(pools[x]["specs"][wx], pools[y]["specs"][wy])
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
