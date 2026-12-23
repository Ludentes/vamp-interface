import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import correlate

from playground.pipeline.export import ExportError, encode, export_song, export_variant, page_steps, resolve
from playground.pipeline.run_record import write_run
from scripts.music_spec.lyrics import load_lyrics, norm

REPO = Path(__file__).resolve().parents[3]
BUILD = REPO / "exp_output/fundamentals_acceptance/spike_gap_band/builds/jazz_ru_a1_tr5_pexp60fixvib"
LEAD = REPO / "data/song_spec/drafts/fundamentals/jazz_ru_a1.lead"
LYRICS = REPO / "data/song_spec/lyrics/umka_jazz.ru.txt"


def titled(folder: Path) -> Path:
    run = folder / "title.json"
    run.write_text(json.dumps({"song": {"title": {"en": "T", "ru": "П"}}, "steps": []}))
    return run


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("song")
    v = export_variant(BUILD, LEAD, out, "original", {"en": "Original", "ru": "Оригинал"}, {})
    return out, v


def test_chords_of_the_spike_build(exported):
    _, v = exported
    built = json.loads((BUILD / "logs/score.json").read_text())["chords"]
    assert len(v["chords"]) == len(built) == 43
    assert {k: v["chords"][0][k] for k in ("onset_q", "symbol", "roman", "function")} == {
        "onset_q": 0.0, "symbol": "Fm7", "roman": "ii7", "function": "S"}
    bridge = next(c for c in v["chords"] if c["onset_q"] == 72.0)   # Bbm7 in Ab, the bridge's own key
    assert (bridge["symbol"], bridge["roman"]) == ("Bbm7", "ii7")
    assert v["bpm"] == 120 and v["metre"] == "4/4" and v["bars"] == 36 and v["length_q"] == 144.0
    assert [(s["name"], s["onset_q"]) for s in v["sections"]] == [
        ("intro", 0.0), ("a", 8.0), ("b", 72.0), ("a", 104.0), ("outro", 136.0)]


def test_stressed_syllables_match_the_lyric_file(exported):
    _, v = exported
    sung = [n for n in v["melody"] if n["syllable"] != "_"]
    want = load_lyrics(LYRICS).syllables
    assert [(norm(n["syllable"]), n["stressed"]) for n in sung] == [(s.text, s.stressed) for s in want]
    assert not any(n["stressed"] for n in v["melody"] if n["syllable"] == "_")
    assert v["melody"][0]["onset_q"] >= 8.0   # times count from the start of the built song, intro included


def test_stems_are_written_and_as_long_as_the_song(exported):
    out, v = exported
    for part in ("band", "voice"):
        stem = v["stems"][part]
        assert (out / stem["file"]).stat().st_size > 100_000
        assert stem["length_s"] >= 72.0


def test_checks_are_plain_bilingual_sentences(exported):
    _, v = exported
    assert all(set(c) == {"en", "ru", "new"} and c["en"] and c["ru"] for c in v["checks"])


def test_a_lead_that_is_not_the_builds_is_refused(tmp_path):
    other = tmp_path / "jazz_ru_a1.lead"
    other.write_text(LEAD.read_text().replace("chords: Fm7 Bb7 |", "chords: Fm7 C7 |", 1))
    with pytest.raises(ExportError, match="does not match"):
        export_variant(BUILD, other, tmp_path, "x", {"en": "x", "ru": "x"}, {})


def test_export_song_lifts_the_shared_fields(exported, tmp_path):
    out, v = exported
    second = copy.deepcopy(v) | {"id": "second"}
    path = export_song("test", [v, second], [], out, None, run=titled(out))
    song = json.loads(path.read_text())
    assert (song["id"], song["bpm"], song["metre"], song["bars"], song["length_q"]) == ("test", 120, "4/4", 36, 144.0)
    assert song["sections"][1] == {"name": "a", "onset_q": 8.0}
    assert [x["id"] for x in song["variants"]] == ["original", "second"]
    assert "bpm" not in song["variants"][0]


def test_export_song_shares_one_band_stem(exported, tmp_path):
    _, v = exported
    for part in ("original_band.m4a", "original_voice.m4a", "second_band.m4a"):
        (tmp_path / part).write_bytes(b"x")
    second = copy.deepcopy(v) | {"id": "second"}
    second["stems"]["band"]["file"] = "second_band.m4a"
    song = json.loads(export_song("test", [v, second], [], tmp_path, ["original", "second"], run=titled(tmp_path)).read_text())
    assert song["variants"][1]["stems"]["band"] == song["variants"][0]["stems"]["band"]
    assert not (tmp_path / "second_band.m4a").exists()


@pytest.mark.parametrize("key,value", [("length_q", 148.0), ("bpm", 96)])
def test_unequal_length_or_tempo_is_refused(exported, tmp_path, key, value):
    _, v = exported
    second = copy.deepcopy(v) | {"id": "second", key: value}
    with pytest.raises(ExportError, match=key):
        export_song("test", [v, second], [], tmp_path, None, run=titled(tmp_path))


def test_stems_over_three_megabytes_are_refused(exported, tmp_path):
    _, v = exported
    for part in ("original_band.m4a", "original_voice.m4a"):
        (tmp_path / part).write_bytes(b"x" * 1_600_000)
    with pytest.raises(ExportError, match="3 MB"):
        export_song("test", [v], [], tmp_path, None, run=titled(tmp_path))


def test_resolve_reads_a_claim_and_fails_on_an_absent_field(exported):
    _, v = exported
    song = {"variants": [v]}
    assert resolve(song, "variants[0].chords[0].roman") == "ii7"
    for bad in ("variants[0].chords[0].colour", "variants[1].id", "variants[0].chords[999].roman",
                "variants[0].chords[-1].roman", "variants..id"):
        with pytest.raises(ExportError):
            resolve(song, bad)


def test_encode_adds_no_delay(tmp_path):
    sr = 44100
    x = np.zeros((sr * 2, 2), np.float32)
    x[sr // 2: sr // 2 + 4000] = np.random.default_rng(0).uniform(-0.5, 0.5, (4000, 1))
    sf.write(tmp_path / "a.wav", x, sr)
    encode(tmp_path / "a.wav", tmp_path / "a.m4a")
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", tmp_path / "a.m4a"],
                                      capture_output=True, check=True).stdout)["streams"][0]
    assert (probe["codec_name"], probe["channels"]) == ("aac", 2)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp_path / "a.m4a", tmp_path / "b.wav"], check=True)
    y, _ = sf.read(tmp_path / "b.wav", dtype="float32", always_2d=True)
    lag = int(np.argmax(correlate(y[:, 0], x[:, 0], mode="full"))) - (len(x) - 1)
    assert abs(lag) <= 0.005 * sr


def test_page_steps_carry_playable_files_not_checksummed_artefacts(tmp_path):
    steps = tmp_path / "steps"
    steps.mkdir()
    (steps / "1-chords.md").write_text("# Chords\n\n## Chosen\nii-V-I\n\n## Why\nHome.\n")
    out = tmp_path / "song"
    (out / "steps").mkdir(parents=True)
    sf.write(out / "steps/chords.wav", np.zeros(22050), 44100)
    run = write_run(tmp_path / "run", {"title": "T"}, steps, {})
    got = page_steps(run, {"chords": [out / "steps/chords.wav"]}, out)
    assert got == [{"id": "chords", "title": {"en": "Chords", "ru": "Chords"}, "chosen": {"en": "ii-V-I", "ru": "ii-V-I"},
                    "why": {"en": "Home.", "ru": "Home."}, "sound": {"en": "", "ru": ""}, "alternatives": [],
                    "files": [{"file": "steps/chords.wav", "length_s": 0.5}]}]
    with pytest.raises(ExportError, match="missing"):
        page_steps(run, {"chords": [out / "steps/no.m4a"]}, out)

