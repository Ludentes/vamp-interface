"""One table of all our recordings: a row per recording, with its settings, its scores and what people heard.

  .venv/bin/python -m scripts.music_catalog build
  .venv/bin/python -m scripts.music_catalog compare "run = 'pipeline_runs/A' and cell = 'x'" "program like 'DEMON%'" [--measures intelligibility.word_recall ...]

Read from every takes/*.json (settings) and every bench result (scores) under exp_output/. Down: a new take is a new row, and a row stays when its
files are deleted. Across: a new number in the bench becomes a column by itself. Listening notes live in exp_output/music_catalog/ear.csv.
A song is its words and its score, so takes of one song from different programs find each other."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1] / "exp_output"
TABLE, EAR = ROOT / "music_catalog/recordings.parquet", ROOT / "music_catalog/ear.csv"
SKIP = {"workflow", "history", "audio", "status"}
MEASURES = ["intelligibility.word_recall", "intelligibility.asr.whisper.word_recall", "melody.notes_right", "melody.onset_f1_100ms", "completeness.skipped_lines",
            "completeness.repeated_lines", "aesthetics.songeval.mean", "aesthetics.audiobox.PQ", "timbre.hf_hnr_db", "timbre.peak_ringing_db", "room.decay_ms", "artifacts.clicks"]


def _flat(d: dict, at: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{at}{k}.")
        elif isinstance(v, (int, float, str, bool)):
            out[at + k] = v
    return out


def _version(v) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", str(v)))


def _where(audio: str, root: Path) -> str:
    """The recording's place under exp_output, also for files written on another computer or moved."""
    audio = audio.replace("\\", "/")
    for mark in (f"{root}/", "/exp_output/"):
        if mark in audio:
            return audio.split(mark, 1)[1]
    return audio


def _run(json_path: Path, root: Path, marks: tuple) -> str:
    parts = json_path.relative_to(root).parts[:-1]
    return "/".join(parts[:next((i for i, p in enumerate(parts) if p in marks), len(parts))])


def build(root: Path = ROOT) -> pl.DataFrame:
    settings, scores = {}, {}
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ("audio", "raw", "node_modules"))
        for name in sorted(files):
            p = Path(folder) / name
            if not name.endswith(".json") or p.stat().st_size > 2_000_000:
                continue
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not isinstance(j, dict):
                continue
            if "dims" in j and "sha256" in j and "file" in j:
                key = _where(j["file"], root)
                rank = lambda j, p: (_version(j.get("version")), p.stat().st_mtime)       # same bench version: the later score
                if key not in scores or rank(j, p) > rank(*scores[key]):
                    scores[key] = (j, p)
            elif "tag" in j and "seed" in j and j.get("audio"):
                settings[_where(j["audio"], root)] = (j, p)
    rows = []
    for key in sorted(settings.keys() | scores.keys()):
        t, tp = settings.get(key, ({}, None)); s, sp = scores.get(key, ({}, None))
        run = _run(tp or sp, root, ("takes", "results"))
        plain = t.get("plain") or t.get("mode") == "plain"
        row = {"recording": key, "run": run, "date": (re.search(r"20\d\d-\d\d-\d\d", run) or [None])[0], "tag": t.get("tag") or Path(sp).stem,
               "program": t.get("program") or ("ACE in ComfyUI" if t else None), "kind": ("no guide" if plain else "cover") if t else "not a take",
               "genre": t.get("caption"), "has_settings": bool(t), "scored": bool(s)}
        row |= {k: v for k, v in t.items() if k not in SKIP | row.keys() and isinstance(v, (int, float, str, bool))}
        row["lyrics_id"] = hashlib.sha256(t["lyrics"].encode()).hexdigest()[:12] if t.get("lyrics") else None
        if s:
            i = s.get("inputs", {})
            row |= {"sha256": s["sha256"], "bench_version": str(s.get("version")), "score_file": str(sp.relative_to(root)), "lang": s.get("lang") or t.get("lang")}
            row["song_id"] = hashlib.sha256(f"{i.get('lyrics')}|{i.get('score')}".encode()).hexdigest()[:12] if i.get("lyrics") and i.get("score") else None
            checks = s.get("gates", {}).get("checks", {})
            row["failed_gates"] = " ".join(k for k, v in checks.items() if v.get("pass") is False)
            row |= _flat(s["dims"])
        rows.append(row)
    return _frame(rows)


def _frame(rows: list[dict]) -> pl.DataFrame:
    """Whole numbers beside fractions become fractions; any other mix becomes text."""
    kinds: dict[str, set] = {}
    for r in rows:
        for k, v in r.items():
            kinds.setdefault(k, set()).update({type(v)} if v is not None else ())
    data, schema = {}, {}
    for k, ts in kinds.items():
        if ts == {bool}: kind, conv = pl.Boolean, bool
        elif ts == {int}: kind, conv = pl.Int64, int
        elif ts and ts <= {int, float}: kind, conv = pl.Float64, float
        else: kind, conv = pl.String, str
        schema[k] = kind
        data[k] = [None if r.get(k) is None else conv(r[k]) for r in rows]
    return pl.DataFrame(data, schema=schema)


NOT_SAME = ("scored", "has_settings", "run", "date", "tag", "program", "kind", "failed_gates")     # may differ when only one half is there


def grow(old: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    """The new table plus every old row whose files are gone, and the half of a row whose own file is gone."""
    before, rows = {r["recording"]: r for r in old.iter_rows(named=True)}, new.to_dicts()
    for r in rows:
        o = before.get(r["recording"])
        for half in ("scored", "has_settings"):
            # A row that has another setting or score than before is a new take under an old name: nothing is carried over.
            if o and o[half] and not r[half] and all(o.get(k) == v for k, v in r.items() if v is not None and k in o and k not in NOT_SAME):
                r.update({k: v for k, v in o.items() if r.get(k) is None or k in (half, *(NOT_SAME if half == "has_settings" else ()))})
                r["scored"] = r["has_settings"] = True
    new = _frame(rows)
    gone = old.filter(~pl.col("recording").is_in(new["recording"].to_list()))
    return _frame(new.to_dicts() + gone.to_dicts()) if gone.height else new


def with_ear(df: pl.DataFrame, path: Path = EAR) -> pl.DataFrame:
    df = df.drop([c for c in df.columns if c.startswith("ear_")])
    if not path.exists():
        return df
    ear = pl.read_csv(path, infer_schema=False)
    lost = ear.join(df, on=["run", "tag"], how="anti")
    if lost.height:
        raise ValueError(f"{path}: no such recording: {', '.join(lost['tag'])}")
    ear = ear.group_by(["run", "tag"], maintain_order=True).agg(pl.exclude("run", "tag").str.join(" | "))
    return df.join(ear.rename({c: f"ear_{c}" for c in ear.columns if c not in ("run", "tag")}), on=["run", "tag"], how="left")


def sign_flip(d: list[float]) -> float:
    """Two-sided chance of so lopsided a result if the sign of every song's difference were a coin toss (Wilcoxon's
    signed ranks: like the median shown beside it, one odd song cannot decide it)."""
    order = sorted(round(abs(x), 9) for x in d)
    ranks = [0 if round(x, 9) == 0 else (order.index(round(abs(x), 9)) + len(order) - order[::-1].index(round(abs(x), 9)) + 1) / 2 * (1 if x > 0 else -1) for x in d]
    seen = abs(sum(ranks)) - 1e-9
    if len(d) <= 16:
        return sum(abs(sum(x * s for x, s in zip(ranks, z))) >= seen for z in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)
    rng = random.Random(0)
    return (1 + sum(abs(sum(x * rng.choice((1, -1)) for x in ranks)) >= seen for _ in range(20000))) / 20001


def compare(a: pl.DataFrame, b: pl.DataFrame, measures: list[str], any_genre: bool = False) -> pl.DataFrame:
    """b against a on the same song, style and seed (any_genre: the styles may differ). Each song counts once: the median over its takes."""
    keys = ["song_id", "seed"] if any_genre else ["song_id", "genre", "seed"]
    a, b = (x.filter(pl.all_horizontal(pl.col(keys).is_not_null())) for x in (a, b))
    for name, x in (("first", a), ("second", b)):
        twice = x.group_by(keys).agg(pl.col("run").unique(), pl.col("tag")).filter(pl.col("tag").list.len() > 1)
        if twice.height:
            raise ValueError(f"the {name} side has more than one take for a pair, narrow it: {twice['tag'][0].to_list()} in {twice['run'][0].to_list()}")
    itself = set(a["recording"]) & set(b["recording"])
    if itself:
        raise ValueError(f"{len(itself)} recordings are on both sides, for example {min(itself)}")
    both, rows = a.join(b, on=keys, suffix="_b"), []
    for m in measures:
        if m not in a.columns or m not in b.columns:
            continue
        # Bench 1.5 reads pitch differently, which moved the sound numbers by 0.7 to 1.9 dB: compare them within one version only.
        x = (both.filter(pl.col("bench_version") == pl.col("bench_version_b")) if m.startswith("timbre.") else both).select("song_id", pl.col(m).cast(pl.Float64).alias("a"), pl.col(m + "_b").cast(pl.Float64).alias("b")).fill_nan(None).drop_nulls()
        if not x.height:
            continue
        per = x.group_by("song_id").agg(pl.col("a").median(), pl.col("b").median(), (pl.col("b") - pl.col("a")).median().alias("d"))
        d = per["d"].to_list()
        rows.append({"measure": m, "songs": len(d), "pairs": x.height, "first": statistics.median(per["a"]), "second": statistics.median(per["b"]),
                     "difference": statistics.median(d), "lowest": min(d), "highest": max(d), "songs_higher": sum(v > 1e-9 for v in d),
                     "songs_lower": sum(v < -1e-9 for v in d), "p": sign_flip(d)})
    return pl.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True); sub.add_parser("build")
    c = sub.add_parser("compare"); c.add_argument("first", help="SQL condition on the table"); c.add_argument("second"); c.add_argument("--any-genre", action="store_true", help="pair a song with itself in another style"); c.add_argument("--measures", nargs="+", default=MEASURES)
    a = ap.parse_args(argv)
    if a.do == "build":
        df = build(); before = 0
        if TABLE.exists():
            old = pl.read_parquet(TABLE); before = old.height; df = grow(old, df)
        df = with_ear(df)
        TABLE.parent.mkdir(parents=True, exist_ok=True); tmp = TABLE.with_suffix(".tmp"); df.write_parquet(tmp); tmp.replace(TABLE)
        print(f"{df.height} recordings ({df.height - before:+d}), {df.width} columns, {df['scored'].sum()} scored, {df['song_id'].n_unique()} songs -> {TABLE}")
        return 0
    df = pl.read_parquet(TABLE)
    pick = lambda q: pl.SQLContext(t=df).execute(f"SELECT * FROM t WHERE {q}", eager=True)
    first, second = pick(a.first), pick(a.second)
    unknown = [m for m in a.measures if m not in df.columns]
    if unknown:
        ap.error(f"no such measure: {', '.join(unknown)}")
    try:
        r = compare(first, second, a.measures, a.any_genre)
    except ValueError as error:
        ap.error(str(error))
    print(f"{first.height} recordings against {second.height}; the pairs column says how many of them were used\n")
    if not r.height:
        print("no song, style and seed is on both sides"); return 1
    print("| measure | songs | pairs | first | second | typical difference | lowest to highest song | higher in | lower in | chance |\n|---|---|---|---|---|---|---|---|---|---|")
    for x in r.iter_rows(named=True):
        print("| {measure} | {songs} | {pairs} | {first:.3g} | {second:.3g} | {difference:+.3g} | {lowest:+.3g} to {highest:+.3g} | {songs_higher} | {songs_lower} | {p:.3f} |".format(**x))
    return 0


if __name__ == "__main__":
    sys.exit(main())
