"""The table of recordings: one row per recording, new measures become columns, comparisons count songs and not seeds."""
import json

import pytest

pl = pytest.importorskip("polars")
from scripts import music_catalog as mc  # noqa: E402


def write(root, run, tag, *, genre="rock", song="A", seed=1, words=0.9, version="1.5", program=None, sub="results/harness", extra=None, take=True, sha=None):
    audio = root / run / "audio" / f"{tag}.flac"
    if take:
        t = {"tag": tag, "cell": tag.rsplit("_s", 1)[0], "seed": seed, "audio": str(audio), "caption": genre, "lang": "ru", "seconds": 40.0, "status": "success",
             "lyrics": "la", "noise_start": 3, "strength": 1.0, "timbre_ref": None, "jitter": "off", "workflow": {"6": {}}}
        if program:
            t["program"] = program
        p = root / run / "takes" / f"{tag}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(t))
    h = {"file": str(audio), "sha256": sha or f"{run}/{tag}", "version": version, "lang": "ru", "inputs": {"lyrics": "L" + song, "score": "S" + song},
         "dims": {"intelligibility": {"word_recall": words, "asr": {"gigaam": {"hyp": "la la"}}}, **(extra or {})},
         "gates": {"checks": {"g1": {"pass": True}, "g2": {"pass": False}, "g3": {"pass": None}}}}
    p = root / run / sub / f"{tag}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(h))


def test_joins_settings_and_scores_in_one_row(tmp_path):
    write(tmp_path, "pipeline_runs/2026-12-25-x", "a_s1")
    row = mc.build(tmp_path).row(0, named=True)
    assert (row["run"], row["date"], row["tag"], row["seed"], row["genre"], row["program"]) == ("pipeline_runs/2026-12-25-x", "2026-12-25", "a_s1", 1, "rock", "ACE in ComfyUI")
    assert row["intelligibility.word_recall"] == 0.9 and row["failed_gates"] == "g2" and "workflow" not in row


def test_newest_score_wins_and_copies_do_not_add_rows(tmp_path):
    write(tmp_path, "r", "a_s1", words=0.5, version="1.4", sub="results/old", sha="x")
    write(tmp_path, "r", "a_s1", words=0.7, version="1.5", sha="x")
    write(tmp_path, "r", "a_s1", words=0.6, version="1.10", sub="results/newer", sha="x")
    df = mc.build(tmp_path)
    assert df.height == 1 and df["intelligibility.word_recall"][0] == 0.6


def test_a_new_measure_becomes_a_column_and_old_rows_stay_empty(tmp_path):
    write(tmp_path, "r", "a_s1"); write(tmp_path, "r", "b_s1", extra={"tremble": {"hz": 5}})
    df = mc.build(tmp_path).sort("tag")
    assert df["tremble.hz"].to_list() == [None, 5]


def test_unscored_take_and_scored_file_without_settings_are_both_kept(tmp_path):
    write(tmp_path, "r", "guide", take=False)
    write(tmp_path, "r", "a_s1"); (tmp_path / "r/results/harness/a_s1.json").unlink()
    df = mc.build(tmp_path).sort("tag")
    assert df["scored"].to_list() == [False, True] and df["has_settings"].to_list() == [True, False]


def test_rows_whose_files_are_gone_stay_in_the_table(tmp_path):
    write(tmp_path, "r", "a_s1"); old = mc.build(tmp_path)
    (tmp_path / "r/results/harness/a_s1.json").unlink(); (tmp_path / "r/takes/a_s1.json").unlink(); write(tmp_path, "r", "b_s1")
    df = mc.grow(old, mc.build(tmp_path))
    assert sorted(df["tag"]) == ["a_s1", "b_s1"]
    assert mc.grow(df, mc.build(tmp_path)).height == 2


def test_opinions_by_ear_are_added(tmp_path):
    write(tmp_path, "r", "a_s1"); ear = tmp_path / "ear.csv"
    ear.write_text("run,tag,date,listener,verdict,words\nr,a_s1,2026-12-23,K,good,very good\n")
    assert mc.with_ear(mc.build(tmp_path), ear)["ear_verdict"][0] == "good"
    ear.write_text("run,tag,date,listener,verdict,words\nr,typo_s1,2026-12-23,K,good,x\n")
    with pytest.raises(ValueError, match="typo_s1"):
        mc.with_ear(mc.build(tmp_path), ear)


def test_compare_pairs_by_song_and_seed_and_counts_songs(tmp_path):
    for i, song in enumerate("ABCDEF"):
        for seed in (1, 2, 3):
            write(tmp_path, "ours", f"{song}_s{seed}", song=song, seed=seed, words=0.8)
            write(tmp_path, "theirs", f"{song}_s{seed}", song=song, seed=seed, words=0.9, program="DEMON")
    write(tmp_path, "theirs", "lonely_s1", song="Z", seed=1, words=0.1, program="DEMON")
    df = mc.build(tmp_path)
    r = mc.compare(df.filter(pl.col("run") == "ours"), df.filter(pl.col("run") == "theirs"), ["intelligibility.word_recall"])
    row = r.row(0, named=True)
    assert row["songs"] == 6 and row["pairs"] == 18 and row["difference"] == pytest.approx(0.1) and row["songs_higher"] == 6
    assert row["p"] == pytest.approx(2 / 2 ** 6)          # six songs, not eighteen takes


def test_compare_refuses_two_takes_for_one_pair(tmp_path):
    write(tmp_path, "ours", "a_s1"); write(tmp_path, "ours", "copy_s1"); write(tmp_path, "theirs", "a_s1")
    df = mc.build(tmp_path)
    with pytest.raises(ValueError, match="more than one"):
        mc.compare(df.filter(pl.col("run") == "ours"), df.filter(pl.col("run") == "theirs"), ["intelligibility.word_recall"])


def test_sound_measures_are_not_compared_across_bench_versions(tmp_path):
    for run, version in (("ours", "1.4"), ("theirs", "1.5")):
        write(tmp_path, run, "a_s1", version=version, extra={"timbre": {"hf_hnr_db": 9.0}})
    df = mc.build(tmp_path)
    r = mc.compare(df.filter(pl.col("run") == "ours"), df.filter(pl.col("run") == "theirs"), ["intelligibility.word_recall", "timbre.hf_hnr_db"])
    assert r["measure"].to_list() == ["intelligibility.word_recall"]


def test_one_tune_in_several_styles_is_paired_by_style_but_counts_as_one_song(tmp_path):
    for run, words in (("ours", 0.8), ("theirs", 0.9)):
        for genre in ("rock", "funk"):
            write(tmp_path, run, f"{genre}_s1", genre=genre, words=words)
    df = mc.build(tmp_path)
    row = mc.compare(df.filter(pl.col("run") == "ours"), df.filter(pl.col("run") == "theirs"), ["intelligibility.word_recall"]).row(0, named=True)
    assert (row["songs"], row["pairs"]) == (1, 2)


def test_two_styles_of_the_same_tune_can_be_compared(tmp_path):
    write(tmp_path, "r", "rock_s1"); write(tmp_path, "r", "funk_s1", genre="funk")
    df = mc.build(tmp_path)
    r = mc.compare(df.filter(pl.col("genre") == "rock"), df.filter(pl.col("genre") == "funk"), ["intelligibility.word_recall"], any_genre=True)
    assert r["pairs"].to_list() == [1]


@pytest.mark.parametrize("gone,kept", [("results/harness", "takes"), ("takes", "results/harness")])
def test_a_row_keeps_the_half_whose_file_is_gone(tmp_path, gone, kept):
    write(tmp_path, "r", "a_s1"); old = mc.build(tmp_path)
    (tmp_path / "r" / gone / "a_s1.json").unlink()
    row = mc.grow(old, mc.build(tmp_path)).row(0, named=True)
    assert row == old.row(0, named=True)


def test_a_new_take_under_an_old_name_does_not_inherit_the_old_scores(tmp_path):
    write(tmp_path, "r", "a_s1", genre="rock"); old = mc.build(tmp_path)
    (tmp_path / "r/results/harness/a_s1.json").unlink()
    t = tmp_path / "r/takes/a_s1.json"; t.write_text(t.read_text().replace('"rock"', '"funk"'))
    row = mc.grow(old, mc.build(tmp_path)).row(0, named=True)
    assert row["genre"] == "funk" and not row["scored"] and row.get("intelligibility.word_recall") is None


def test_chance_belongs_to_the_difference_that_is_shown():
    assert mc.sign_flip([0.01] * 11 + [-5.0]) < 0.05            # one odd song does not hide eleven that agree


def test_a_recording_is_not_compared_with_itself(tmp_path):
    write(tmp_path, "r", "a_s1"); df = mc.build(tmp_path)
    with pytest.raises(ValueError, match="both sides"):
        mc.compare(df, df, ["intelligibility.word_recall"])
