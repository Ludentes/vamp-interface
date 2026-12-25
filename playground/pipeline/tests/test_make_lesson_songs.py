import json

import numpy as np
import pyloudnorm
import pytest
import soundfile as sf

from playground.pipeline import make_lesson_songs as M
from playground.pipeline.export import ExportError

RATE = 44100


def tone(path, gain, seconds=4.0):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(path, np.repeat(gain * np.sin(2 * np.pi * 440 * t)[:, None], 2, axis=1), RATE)
    return path


@pytest.fixture
def written(monkeypatch):
    """What goes to the encoder, without encoding."""
    heard = {}
    monkeypatch.setattr(M, "encode", lambda wav, target: heard.setdefault(target.name, sf.read(wav)[0]))
    return heard


def test_a_quiet_and_a_loud_recording_come_out_equally_loud(tmp_path, written):
    for name, gain in (("quiet", 0.02), ("loud", 0.7)):
        M.recording_stem(tone(tmp_path / f"{name}.wav", gain), tmp_path / f"{name}.m4a", 3.0)
    levels = [pyloudnorm.Meter(RATE).integrated_loudness(y) for y in written.values()]
    assert levels == pytest.approx([M.LOUDNESS] * 2, abs=0.05)


def test_a_recording_that_ends_before_the_song_is_refused(tmp_path, written):
    with pytest.raises(ExportError, match="cut short"):
        M.recording_stem(tone(tmp_path / "x.wav", 0.1), tmp_path / "x.m4a", 5.0)


def test_a_recording_with_a_lone_loud_peak_is_refused_not_clipped(tmp_path, written):
    source = tone(tmp_path / "x.wav", 0.01)
    y, _ = sf.read(source)
    y[1000] = 0.9
    sf.write(source, y, RATE)
    with pytest.raises(ExportError, match="peak"):
        M.recording_stem(source, tmp_path / "x.m4a", 3.0)


def test_the_genre_plans_use_one_seed_and_differ_only_in_the_description():
    for song in ("umka-genres", "umka-genres-en"):
        plan = json.loads((M.WORKS / song / "lesson_song.json").read_text(encoding="utf-8"))
        assert [v["id"] for v in plan["variants"]] == ["rock", "pop", "bossa"]
        assert len({v["recording"].replace(v["id"], "*") for v in plan["variants"]}) == 1


def test_the_blues_plans_name_leads_that_exist():
    for song in ("umka-blues", "umka-blues-en"):
        plan = json.loads((M.WORKS / song / "lesson_song.json").read_text(encoding="utf-8"))
        assert all((M.REPO / v["lead"]).exists() for v in plan["variants"]) and (M.REPO / plan["lyrics"]).exists()


@pytest.mark.parametrize("spoil, says", [
    (lambda plan, melody: None, None),
    (lambda plan, melody: plan["variants"][1].update(recording=plan["variants"][1]["recording"].replace("_s1_", "_s2_")), "seed"),
    (lambda plan, melody: plan["variants"].reverse() or plan["variants"][0].update(id="rock"), "description"),
    (lambda plan, melody: melody[3].update(pitch=60), "other notes"),
])
def test_recordings_must_be_one_tune_in_several_genres(spoil, says):
    plan = json.loads((M.WORKS / "umka-genres/lesson_song.json").read_text(encoding="utf-8"))
    if not (M.REPO / plan["variants"][0]["recording"]).is_file():
        pytest.skip("audio is not in git")
    melody = [dict(n) for n in json.loads((M.SONGS / "umka-genres/song.json").read_text(encoding="utf-8"))["variants"][0]["melody"]]
    spoil(plan, melody)
    problems = M.take_problems(plan, melody)
    assert problems == [] if says is None else says in "; ".join(problems)


def test_missing_audio_is_reported_before_anything_is_written(tmp_path, monkeypatch):
    plan = json.loads((M.WORKS / "umka-genres/lesson_song.json").read_text(encoding="utf-8"))
    plan["variants"][2]["recording"] = "nowhere.flac"
    (tmp_path / "x").mkdir()
    (tmp_path / "x/lesson_song.json").write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(M, "WORKS", tmp_path)
    monkeypatch.setattr(M, "SONGS", tmp_path / "songs")
    with pytest.raises(SystemExit, match="nowhere"):
        M.make("x")
    assert not (tmp_path / "songs").exists()


def test_trimming_counts_the_bars_again_and_refuses_to_lose_a_note():
    note = {"onset_q": 8.0, "dur_q": 2.0, "pitch": 60}
    score = {"melody": [note], "chords": [{"onset_q": 0.0}, {"onset_q": 4.0}], "bars": 5, "length_q": 20.0,
             "sections": [{"name": "verse", "onset_q": 0.0}, {"name": "chorus", "onset_q": 12.0}]}
    out = M.trimmed(score, 2, 4)
    assert (out["melody"][0]["onset_q"], out["chords"], out["bars"], out["length_q"]) == (4.0, [{"onset_q": 0.0}], 3, 12.0)
    assert [s["onset_q"] for s in out["sections"]] == [0.0, 8.0]
    with pytest.raises(ExportError, match="leave out 1"):
        M.trimmed(score, 4, 5)


def test_the_recording_starts_at_the_first_kept_bar(tmp_path, written):
    y = np.zeros((4 * RATE, 2))
    y[2 * RATE:] = 0.1 * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)[:, None]
    sf.write(tmp_path / "x.wav", y, RATE)
    stem = M.recording_stem(tmp_path / "x.wav", tmp_path / "x.m4a", 2.0, 2.0)
    assert stem["length_s"] == 2.0 and np.abs(written["x.m4a"][:1000]).max() > 0.05
