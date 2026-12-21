"""Electro-swing acceptance run, Compose stage: check one or more staged drafts (CPU only).

For each run name: re-run every stage validator on its artifacts.json (electro_swing style read from the
artifacts), score_spec (all gates including G6_pushes, and the group means), phrase_check (+ rests inside words),
and a push probe: where each pushed stressed syllable starts and the beat it is felt on (bar:beat, seconds).

Usage (from the repo root, fixed venv):
    .venv-music/bin/python exp_output/electro_swing/acceptance/scripts/check_draft.py NAME [NAME ...] [--out FILE]
Run logs: exp_output/electro_swing/acceptance/staged/<NAME>/; drafts: .../acceptance/drafts/<NAME>.abc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import phrase_check, score_spec, staged  # noqa: E402
from scripts.music_spec.spec import load_draft, syllable_tokens  # noqa: E402

A = REPO / "exp_output/electro_swing/acceptance"


def bar_beat(spec, t: float) -> str:
    for i, (s, l, meter) in enumerate(spec.bars):
        if s - 1e-9 <= t < s + l - 1e-9:
            return f"{i + 1}:{(t - s) / spec.beat_length(meter) + 1:g}"
    return f"end+{t - (spec.bars[-1][0] + spec.bars[-1][1]):g}"


def push_probe(spec) -> list[dict]:
    felt = spec.felt_onsets()
    pitch_felt = spec.felt_pitch_onsets()
    out = []
    for i, ((text, first, run), syl) in enumerate(zip(syllable_tokens(spec), spec.lyrics.syllables)):
        if id(first) in felt:
            f = felt[id(first)]
            out.append({"syllable": i, "text": text, "line": first.line + 1,
                        "onset_q": round(first.onset, 3), "onset_bar_beat": bar_beat(spec, first.onset),
                        "onset_s": round(spec.seconds(first.onset), 3),
                        "felt_q": round(f, 3), "felt_bar_beat": bar_beat(spec, f),
                        "felt_s": round(spec.seconds(f), 3),
                        "early_by_eighths": round((f - first.onset) * 2, 3),
                        "pitch_judged_at_felt_chord": id(first) in pitch_felt,
                        "chord_at_onset": getattr(spec.chord_at(first.onset), "symbol", None),
                        "chord_at_felt": getattr(spec.chord_at(f), "symbol", None)})
    return out


def check(name: str) -> dict:
    run = A / "staged" / name
    log = json.loads((run / "log.json").read_text(encoding="utf-8"))
    art = json.loads((run / "artifacts.json").read_text(encoding="utf-8"))
    lines = staged.facts(REPO / log["lyrics"])
    validators = {}
    for st in staged.STAGES:
        if st not in art:
            validators[st] = "missing"
            continue
        try:
            validators[st] = staged.VALIDATORS[st](lines, art)
        except Exception as e:  # noqa: BLE001
            validators[st] = f"raised {type(e).__name__}: {e}"
    out = {"name": name, "style": art.get("style"), "plan": {k: art.get("plan", {}).get(k) for k in ("meter", "key", "bpm")},
           "validators": validators, "stages_log": log.get("stages"), "stalls": log.get("stalls"),
           "reuse": log.get("reuse")}
    abc = A / "drafts" / f"{name}.abc"
    if not abc.exists():
        out["draft"] = "none (composer did not finish)"
        return out
    spec = load_draft(abc)
    out["score_spec"] = score_spec.score(spec)
    cal = phrase_check.load_calibration()
    pc = phrase_check.check(phrase_check.from_spec(spec, abc.stem), cal)
    pc["findings"] += phrase_check.rests_inside_words(spec)
    out["phrase_check"] = pc
    pushes = push_probe(spec)
    n_stressed = sum(s.stressed for s in spec.lyrics.syllables)
    out["pushes"] = {"count": len(pushes), "stressed": n_stressed,
                     "share": round(len(pushes) / n_stressed, 3) if n_stressed else None, "list": pushes}
    out["all_pass"] = (all(v == [] for v in validators.values()) and out["score_spec"]["pass"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = [check(n) for n in a.names]
    for r in res:
        v = {k: (len(x) if isinstance(x, list) else x) for k, x in r["validators"].items()}
        s = r.get("score_spec")
        if s:
            fails = {k: x for k, x in s["gates"].items() if x}
            print(f"{r['name']}: plan {r['plan']} validators {v} gates_pass={s['pass']} {fails or ''} means {s['means']}"
                  f" pushes {r['pushes']['count']}/{r['pushes']['stressed']} phrase findings {len(r['phrase_check']['findings'])}"
                  f" ALL_PASS={r['all_pass']}")
        else:
            print(f"{r['name']}: validators {v}; {r.get('draft')}; stalls {len(r.get('stalls') or [])}")
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
