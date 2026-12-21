"""Regression snapshot for the style refactor (electro-swing design, *Testing*: "Regression first").

Runs every stage validator on every committed staged-artifact set (exp_output/song_spec/staged/*,
exp_output/final_v3/staged/*, exp_output/electro_swing/acceptance/staged/*: artifacts.json and r1_artifacts.json),
and score_spec + phrase_check on every committed draft (data/song_spec/drafts/**/*.abc and the electro-swing
acceptance drafts). Writes the violation lists and score numbers, so a refactor that
must not change common-practice behaviour can be checked to the last digit.

Also snapshots rhythm_feasible over a fixed grid of stress patterns (the plan stage's search), because the push
rule changes that search.

Usage:
    python -m scripts.music_spec.style_regression            # compare with the snapshot, exit 1 on a difference
    python -m scripts.music_spec.style_regression --write    # (re)write the snapshot
    python -m scripts.music_spec.style_regression --diff     # one line per changed entry, exit 1 if any
    python -m scripts.music_spec.style_regression --diff --against REV   # compare with the snapshot at REV
    python -m scripts.music_spec.style_regression --table --against REV  # before/after verdicts of the guard set
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

from . import phrase_check, score_spec, staged
from .spec import load_draft

REPO = Path(__file__).resolve().parents[2]
SNAP_DIR = REPO / "tests/music_spec/snapshots"
ARTIFACT_ROOTS = ("exp_output/song_spec/staged", "exp_output/final_v3/staged",
                  "exp_output/electro_swing/acceptance/staged")
DRAFT_ROOTS = ("data/song_spec/drafts", "exp_output/electro_swing/acceptance/drafts")
GUARD_DRAFTS = ("data/song_spec/drafts/umka_v3/", "exp_output/electro_swing/acceptance/drafts/")  # 10 v3 + 3 electro
PARTS = ("validators", "drafts", "feasibility")


def tracked(pattern_dirs: tuple[str, ...], suffixes: tuple[str, ...]) -> list[Path]:
    """Files under these dirs that git tracks (so the snapshot does not depend on local scratch output)."""
    out = subprocess.run(["git", "ls-files", *pattern_dirs], cwd=REPO, capture_output=True, text=True,
                         check=True).stdout.split()
    return sorted(REPO / p for p in out if p.endswith(suffixes))


def artifact_sets() -> list[Path]:
    return [p for p in tracked(ARTIFACT_ROOTS, ("artifacts.json",))]


def lyrics_for(art: Path) -> Path:
    """From the run's log.json; a run without one (ru_S1_prereview) used the default lyrics of its language."""
    log_path = art.parent / "log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else \
        {"lang": art.parent.name.split("_")[0]}
    rel = log.get("lyrics") or f"data/song_spec/lyrics/umka.{log['lang']}.txt"
    return REPO / rel


def validate_set(art: Path) -> dict:
    a = json.loads(art.read_text(encoding="utf-8"))
    try:
        lines = staged.facts(lyrics_for(art))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    out = {}
    for stage in staged.STAGES:
        if stage not in a:
            continue
        try:
            out[stage] = staged.VALIDATORS[stage](lines, a)
        except Exception as e:  # noqa: BLE001  an exception is behaviour too
            out[stage] = f"raised {type(e).__name__}: {e}"
    return out


def draft_scores(abc: Path) -> dict:
    out = {}
    try:
        spec = load_draft(abc)
        out["score_spec"] = score_spec.score(spec)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    try:
        cal = phrase_check.load_calibration()
        r = phrase_check.check(phrase_check.from_spec(spec, abc.stem), cal)
        r["findings"] += phrase_check.rests_inside_words(spec)
        out["phrase_check"] = r
    except Exception as e:  # noqa: BLE001
        out["phrase_check"] = f"raised {type(e).__name__}: {e}"
    return out


def feasibility_grid() -> dict:
    """rhythm_feasible over short stress patterns, meters and bar counts (common practice)."""
    st = staged.COMMON_PRACTICE
    out = {}
    for n in range(3, 9):
        for bits in itertools.product((False, True), repeat=n):
            if not any(bits):
                continue
            pat = "".join("/" if b else "x" for b in bits)
            for meter in ("4/4", "3/4", "6/8"):
                for bars in (1, 2):
                    out[f"{pat} {meter} {bars}"] = staged.rhythm_feasible(
                        tuple(bits), meter, bars, st.syncopation.max_equal_run, st.stress_on_beat, st.syncopation.max_short_share)
    return out


def snapshot() -> dict[str, dict]:
    validators = {str(p.relative_to(REPO)): validate_set(p) for p in artifact_sets()}
    drafts = {str(p.relative_to(REPO)): draft_scores(p) for p in tracked(DRAFT_ROOTS, (".abc",))}
    return {"validators": validators, "drafts": drafts, "feasibility": feasibility_grid()}


def dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n"


def _leaves(x, path: tuple) -> dict[tuple, object]:
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_leaves(v, path + (str(k),)))
        return out or {path: x}
    if isinstance(x, list) and x:
        out = {}
        for i, v in enumerate(x):
            out.update(_leaves(v, path + (str(i),)))
        return out
    return {path: x}


def diff(old: dict[str, dict], new: dict[str, dict]) -> list[str]:
    """One line per changed leaf (`"{part} {key} {path}: {old!r} -> {new!r}"`), plus `added` / `removed` per entry.

    Dicts and lists are walked by key / index; the path is joined with spaces."""
    out = []
    for part in sorted(set(old) | set(new)):
        o, n = old.get(part, {}), new.get(part, {})
        for key in sorted(set(o) | set(n)):
            if key not in n:
                out.append(f"{part} {key}: removed")
            elif key not in o:
                out.append(f"{part} {key}: added")
            elif o[key] != n[key]:
                lo, ln = _leaves(o[key], ()), _leaves(n[key], ())
                for path in sorted(set(lo) | set(ln)):
                    a, b = lo.get(path, "<absent>"), ln.get(path, "<absent>")
                    if a != b:
                        out.append(f"{' '.join((part, key, *path))}: {a!r} -> {b!r}")
    return out


def stored(against: str | None = None) -> dict[str, dict]:
    """The snapshot files from the working tree, or from `git show REV:<path>` when `against` is given."""
    out = {}
    for part in PARTS:
        path = SNAP_DIR / f"style_regression_{part}.json"
        if against:
            rel = path.relative_to(REPO).as_posix()
            text = subprocess.run(["git", "show", f"{against}:{rel}"], cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout
        else:
            text = path.read_text(encoding="utf-8")
        out[part] = json.loads(text)
    return out


def _verdict(entry: dict) -> tuple:
    """(pass, failing gates, group means, {group.score: value}) of one draft's snapshot entry."""
    if entry is None:
        return ("absent", "—", {}, {})
    ss = entry.get("score_spec") if isinstance(entry, dict) else None
    if not isinstance(ss, dict):
        return (None, entry.get("error", "?") if isinstance(entry, dict) else "?", {}, {})
    fails = ", ".join(g for g, v in ss.get("gates", {}).items() if v) or "none"
    scores = {f"{g}.{k}": v for g, d in ss.get("scores", {}).items() for k, v in d.items()}
    return ss.get("pass"), fails, ss.get("means", {}), scores


def _num(x) -> str:
    if x is None:
        return "—"
    return f"{x:.2f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def verdict_table(old: dict, new: dict, drafts: list[str]) -> str:
    """Markdown, one row per draft: pass before/after, failing gates before/after, group means before/after and
    the scores that changed (`old → new`, two decimals). `old` and `new` are snapshots (or their "drafts" part)."""
    od, nd = old.get("drafts", old), new.get("drafts", new)
    yes = {True: "yes", False: "no", None: "error", "absent": "not in snapshot"}
    rows = ["| draft | pass | failing gates | group means | changed scores |", "|---|---|---|---|---|"]
    for name in drafts:
        (p0, f0, m0, s0), (p1, f1, m1, s1) = _verdict(od.get(name)), _verdict(nd.get(name))
        groups = sorted(set(m0) | set(m1))
        means = "; ".join(f"{g} {_num(m0.get(g))}" + ("" if m0.get(g) == m1.get(g) else f" → {_num(m1.get(g))}")
                          for g in groups)
        changed = "; ".join(f"{k} {_num(s0.get(k, '—'))} → {_num(s1.get(k, '—'))}"
                            for k in sorted(set(s0) | set(s1)) if s0.get(k) != s1.get(k)) or "none"
        pas = yes[p0] if p0 == p1 else f"{yes[p0]} → {yes[p1]}"
        fails = f0 if f0 == f1 else f"{f0} → {f1}"
        rows.append(f"| {Path(name).stem} | {pas} | {fails} | {means} | {changed} |")
    return "\n".join(rows)


def guard_drafts(snap: dict) -> list[str]:
    return sorted(k for k in snap["drafts"] if k.startswith(GUARD_DRAFTS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--diff", action="store_true", help="print one line per changed entry; exit 1 if any")
    ap.add_argument("--against", metavar="REV", help="read the snapshot files from this git revision")
    ap.add_argument("--table", action="store_true", help="markdown before/after verdicts of the guard set")
    a = ap.parse_args(argv)
    snap = snapshot()
    if a.table:
        new = {k: json.loads(dump(v)) for k, v in snap.items()}
        print(verdict_table(stored(a.against), new, guard_drafts(new)))
        return 0
    if a.diff:
        # through dump/loads so the comparison sees what --write would store (tuples as lists, keys as str)
        lines = diff(stored(a.against), {k: json.loads(dump(v)) for k, v in snap.items()})
        print("\n".join(lines) if lines else "no differences")
        return 1 if lines else 0
    if a.write:
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        for k, v in snap.items():
            (SNAP_DIR / f"style_regression_{k}.json").write_text(dump(v), encoding="utf-8")
        print("written", {k: len(v) for k, v in snap.items()})
        return 0
    bad = [k for k, v in snap.items()
           if (SNAP_DIR / f"style_regression_{k}.json").read_text(encoding="utf-8") != dump(v)]
    print("differs:" if bad else "identical", bad or "")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
