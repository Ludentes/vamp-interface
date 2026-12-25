"""DEMON against our own takes of the same ten recordings-to-be, from the table: .venv/bin/python OUT/scripts/compare.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import polars as pl  # noqa: E402

from scripts import music_catalog as mc  # noqa: E402

df = pl.read_parquet(mc.TABLE)
dm = df.filter(pl.col("run") == "pipeline_runs/2026-12-25-demon-many-songs")
cells = dm["control"].unique().sort().to_list()
print("controls:", ", ".join(cells), "\n")
ours = df.filter(pl.concat_str(pl.col("run").str.strip_prefix("pipeline_runs/"), pl.lit("/"), pl.col("cell")).is_in(cells))
for name in ("dm_match", "dm_own"):
    theirs = dm.filter(pl.col("cell").str.starts_with(name + "_"))
    print(f"\n## {name}: {theirs['scored'].sum()} of {theirs.height} scored, ours {ours.height}\n")
    r = mc.compare(ours, theirs, mc.MEASURES)
    print("| measure | songs | pairs | ours | DEMON | difference | songs from-to | higher in | lower in | chance |\n|---|---|---|---|---|---|---|---|---|---|")
    for x in r.iter_rows(named=True):
        print("| {measure} | {songs} | {pairs} | {first:.3g} | {second:.3g} | {difference:+.3g} | {lowest:+.3g} to {highest:+.3g} | {songs_higher} | {songs_lower} | {p:.3f} |".format(**x))
    both = ours.join(theirs, on=["song_id", "genre", "seed"], suffix="_b")
    print("\n| ours | words ours | words DEMON | notes ours | notes DEMON |\n|---|---|---|---|---|")
    w, n = "intelligibility.word_recall", "melody.notes_right"
    for x in both.group_by("cell").agg(pl.col(w, w + "_b", n, n + "_b").median()).sort("cell").iter_rows(named=True):
        print(f"| {x['cell']} | {x[w]:.2f} | {x[w + '_b']:.2f} | {x[n]:.2f} | {x[n + '_b']:.2f} |")
