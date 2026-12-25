import json
from pathlib import Path

import numpy as np
import pytest

from playground.pipeline import make_song
from playground.pipeline.export import _stem
from playground.pipeline.tests.test_lessons import decode
from playground.pipeline.voice import SpliceError, splice

SR = 8000


def score(last):
    pitches = [67, last, 67, 67]
    return {"bpm": 60, "vocal": [{"kind": "word", "onset_q": t, "dur_q": 1.0, "pitch": p, "syllable": "la"}
                                 for t, p in zip((1, 2, 4, 5), pitches)]}


def voice(freq, gap=0.0, loud=1.0):
    t = np.arange(7 * SR) / SR
    sings = ((t >= 1) & (t < 3)) | ((t >= 4) & (t < 6))
    return (loud * np.sin(2 * np.pi * freq * t) * np.where(sings, 1.0, gap))[:, None]


def test_only_the_changed_phrase_comes_from_the_second_recording():
    a, b = voice(200), voice(300)
    out, [(start, end)] = splice(a, b, SR, score(64), score(66))
    assert start <= SR and 3 * SR <= end <= 4 * SR
    assert np.allclose(out[SR:3 * SR], b[SR:3 * SR], atol=1e-3) and np.array_equal(out[4 * SR:], a[4 * SR:])


def test_nothing_changed_and_nowhere_to_cut_are_refused():
    with pytest.raises(SpliceError, match="no sung note changed"):
        splice(voice(200), voice(300), SR, score(64), score(64))
    with pytest.raises(SpliceError, match="no silence"):
        splice(voice(200, gap=1.0), voice(300, gap=1.0), SR, score(64), score(66))


def test_a_build_folder_with_an_older_songs_stems_gives_this_songs(tmp_path):
    """The Russian site once sang an older version's words: both versions' files were in the folder."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/score.json").write_text(json.dumps({"draft": "drafts/song_v6.abc"}))
    (tmp_path / "final/stems").mkdir(parents=True)
    for name in ("song_v5", "song_v6"):
        (tmp_path / f"final/stems/{name}_vocal.flac").touch()
    assert _stem(tmp_path, "vocal").name == "song_v6_vocal.flac"
    assert _stem(tmp_path, "drums") is None


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
@pytest.mark.parametrize("variant", ["original", "square", "open-end"])
def test_the_shipped_voice_is_the_one_this_recipe_sings(song, variant):
    recipe = make_song.load_recipe(song)
    lead = {"original": recipe.lead, "square": recipe.square, "open-end": recipe.open}[variant]
    stem = recipe.work / "builds" / variant / "final/stems" / f"{lead.stem}_vocal.flac"
    if not stem.is_file():
        pytest.skip("the builds are only on the computer where the song was made")
    a, b = (decode(p).mean(axis=1) for p in (stem, recipe.out / f"{variant}_voice.m4a"))
    n = min(len(a), len(b))
    assert np.corrcoef(a[:n], b[:n])[0, 1] > 0.99


def test_the_changed_note_is_as_loud_as_the_one_it_replaces():
    out, _ = splice(voice(200), voice(300, loud=0.5), SR, score(64), score(66))
    level = lambda x: np.sqrt(np.mean(x[int(2.1 * SR):int(2.9 * SR)] ** 2))
    assert level(out) == pytest.approx(level(voice(200)), rel=0.02)


def test_the_last_phrase_of_the_song_can_change_and_another_key_is_refused():
    a, b, was, now = voice(200), voice(300), score(64), score(64)
    now["vocal"][3]["pitch"] = 69
    out, [(start, end)] = splice(a, b, SR, was, now)
    assert end == len(a) and np.array_equal(out[:3 * SR], a[:3 * SR])
    for n in now["vocal"]:
        n["pitch"] += 1
    with pytest.raises(SpliceError, match="more than the last note"):
        splice(a, b, SR, was, now)


def test_a_voice_that_sings_other_words_than_the_lead_is_refused(tmp_path):
    other = score(64)
    make_song.check_sung(score(64), other, tmp_path)
    other["vocal"][2]["syllable"] = "lo"
    with pytest.raises(make_song.ExportError, match="note 3"):
        make_song.check_sung(score(64), other, tmp_path)


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
def test_the_open_ending_is_the_same_singing_except_in_its_three_phrases(song):
    out = make_song.SONGS / song
    if not (out / "open-end_voice.m4a").is_file():
        pytest.skip("audio is not in git")
    a, b = (decode(out / f"{v}_voice.m4a").mean(axis=1) for v in ("original", "open-end"))
    bar, n = 44100 * 4 * 60 / 132, min(len(a), len(b))
    changed = np.zeros(n, bool)
    for first, last in ((9, 10), (17, 18), (33, 34)):
        changed[int((first - 1.1) * bar):int((last + 0.3) * bar)] = True
    size = lambda x: np.sqrt(np.mean(x ** 2))
    d, ref = a[:n] - b[:n], size(a)
    assert size(d[~changed]) < 0.1 * ref and size(d[changed]) > 0.5 * ref


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
def test_every_shipped_voice_is_chiaki_whose_terms_allow_it(song):
    """Awata's vocoder and training data are non-commercial: nothing it sang may be on the page."""
    recipe = make_song.load_recipe(song)
    assert json.loads(recipe.voice_config.read_text(encoding="utf-8"))["singer"].startswith("CHiAKi")
    if not (recipe.base / "audio/vocal_dry.wav").is_file():
        pytest.skip("the sung builds are only on the computer where the song was made")
    for base in (recipe.base, recipe.square_base, recipe.open_base):
        log = (base / "openutau/vocal_vib.log").read_text(encoding="utf-8").lower()
        assert "chiaki" in log and "awata" not in log
    # The page's files are compared with the builds under work/ above; those must hold these very voices.
    for variant, base in (("original", recipe.base), ("square", recipe.square_base)):
        used = recipe.work / "builds" / variant / "audio/vocal_dry.wav"
        assert used.read_bytes() == (base / "audio/vocal_dry.wav").read_bytes()


@pytest.mark.parametrize("song", ["umka-jazz", "umka-jazz-en"])
def test_the_finished_recording_was_guided_by_this_songs_chiaki_build(song):
    recipe = make_song.load_recipe(song)
    note = make_song.REPO / (recipe.work / "recording.txt").read_text(encoding="utf-8").strip()
    if not note.is_file():
        pytest.skip("audio is not in git")
    runs = [json.loads(line) for line in (note.parents[2] / "logs/runs.jsonl").read_text(encoding="utf-8").splitlines()]
    guides = {r["guide"] for r in runs if r.get("tag") == note.name.removesuffix("_00001.flac") and r.get("guide")}
    assert len(guides) == 1 and Path(guides.pop()).name.startswith(f"{recipe.base.name}_d_")
    a, b = (decode(p).mean(axis=1) for p in (note, recipe.out / "steps/recording.m4a"))
    n = min(len(a), len(b))
    assert np.corrcoef(a[:n], b[:n])[0, 1] > 0.99


def test_a_span_comes_from_the_other_recording_and_the_rest_is_untouched():
    from playground.pipeline.voice import splice_span
    sr, bpm = 1000, 60
    notes = [{"onset_q": q, "dur_q": 1.0, "pitch": 60, "syllable": "la", "kind": "syllable"} for q in (0, 2, 4, 6)]
    score = {"bpm": bpm, "vocal": notes}
    def sung(value):
        y = np.zeros((8000, 1))
        for n in notes:
            y[int(n["onset_q"] * sr):int((n["onset_q"] + 1) * sr)] = value
        return y
    out = splice_span(sung(0.2), sung(0.5), sr, [score, score], (2, 6))
    assert [round(float(out[t, 0]), 3) for t in (500, 2500, 4500, 6500)] == [0.2, 0.5, 0.5, 0.2]
    assert float(np.abs(out[1500]).max()) == 0


def test_a_span_that_cuts_through_a_note_is_refused():
    from playground.pipeline.voice import SpliceError, splice_span
    score = {"bpm": 60, "vocal": [{"onset_q": 0, "dur_q": 3.0, "pitch": 60, "syllable": "la", "kind": "syllable"},
                                  {"onset_q": 4, "dur_q": 1.0, "pitch": 60, "syllable": "la", "kind": "syllable"}]}
    y = np.zeros((6000, 1))
    with pytest.raises(SpliceError, match="sings across"):
        splice_span(y, y, 1000, [score, {**score, "vocal": [{**score["vocal"][0], "onset_q": 2.5}, score["vocal"][1]]}], (2, 5))


def _spoken(folder, pitches, bpm=120):
    """A build that sings one note a bar for half a bar."""
    (folder / "logs").mkdir(parents=True)
    (folder / "audio").mkdir()
    vocal = [{"kind": "note", "onset_q": 4.0 * i, "dur_q": 2.0, "pitch": p} for i, p in enumerate(pitches)]
    (folder / "logs/score.json").write_text(json.dumps({"bpm": bpm, "form": {"transpose_semitones": 0}, "vocal": vocal}))
    import soundfile as sf
    sf.write(folder / "audio/vocal_dry.wav", np.zeros((8 * 8000, 2)), 8000)
    return folder


def test_a_joined_voice_must_sing_the_score_it_is_given(tmp_path):
    from playground.pipeline.voice import SpliceError, spanned_base
    base, other = _spoken(tmp_path / "a", [60, 64, 64, 60]), _spoken(tmp_path / "b", [72, 70, 70, 72])
    right, wrong = _spoken(tmp_path / "c", [60, 70, 70, 60]), _spoken(tmp_path / "d", [60, 64, 64, 60])
    spanned_base(base, other, (4, 12), right, tmp_path / "out")
    with pytest.raises(SpliceError, match="does not sing"):
        spanned_base(base, other, (4, 12), wrong, tmp_path / "out2")
    with pytest.raises(SpliceError, match="does not sing"):
        spanned_base(base, other, (4, 12), _spoken(tmp_path / "e", [60, 70, 70, 60], bpm=121), tmp_path / "out3")
