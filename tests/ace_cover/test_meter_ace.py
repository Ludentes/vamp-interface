"""The real meter through the guide meta, the caption and the ACE cover drivers (composer-fundamentals design,
*Real time signature through MIDI, renderer, guide, caption and the cover driver*; plan Task 25). No render, no GPU:
the guide's meta builder and the drivers' workflow builders are pure.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/ace_cover/test_meter_ace.py -q
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))

from scripts.music_symbolic import guide  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("ace_common", REPO / "exp_output/final_v3/scripts/ace_common.py")
RA = _load("run_ace", REPO / "exp_output/final_v3/scripts/run_ace.py")
RC = _load("run_cover", REPO / "exp_output/ace_ru_cover/scripts/run_cover.py")


def score(meter=None):
    s = {"bpm": 96, "form": {"key": "C", "transpose_semitones": 0}, "chords": [[0.0, "C"]]}
    if meter is not None:
        s["meter"] = meter
    return s


def test_guide_meta_six_eight():
    m = guide.meta_for(score([[0.0, "6/8", None]]), name="x", build=Path("/b"))
    assert m["meter"] == "6/8" and m["ace_timesignature"] == "6"
    assert m["bar_s"] == 3.0 * 60 / 96   # a 6/8 bar is three quarters


def test_guide_meta_grouped_and_old():
    m = guide.meta_for(score([[0.0, "5/4", "3+2"]]), name="x", build=Path("/b"))
    assert (m["meter"], m["meter_groups"], m["ace_timesignature"]) == ("5/4", "3+2", "2")
    m = guide.meta_for(score(), name="x", build=Path("/b"))           # a score.json from before Task 24
    assert (m["meter"], m["ace_timesignature"], m["bar_s"]) == ("4/4", "4", 240.0 / 96)


def test_caption_meter_words():
    for n in C.CAPTIONS:
        assert C.caption(n, 96, "4/4") == C.caption(n, 96) == C.caption(n, 96, None)
    assert C.caption("capA_dry", 96, "6/8").endswith("96 bpm, in 6/8")
    assert "in 5/4" in C.caption("electro_swing", 96, "5/4")


def guide_json(tmp_path, meta_extra):
    audio = tmp_path / "g_guide.flac"
    audio.write_bytes(b"")
    g = {"name": "g", "bpm": 96, "seconds": 30.0, "keyscale": "C major", "audio": str(audio),
         "score_midi": str(tmp_path / "g_score.mid"), **meta_extra}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(g))
    return p


def cover_args(guide_path):
    return SimpleNamespace(guide=str(guide_path), lyrics=str(REPO / "data/lyrics/umka_en.txt"), lyric_mode="plain",
                           caption="capA_dry", lang="en", ace_lang=None, strength=1.0, timbre_ref=None, source="fsq",
                           no_aas=True, noise_start=None, cell="c")


def test_run_cover_takes_the_time_signature(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "stage_input", lambda p: f"staged/{Path(p).name}")
    monkeypatch.setattr(RC, "lyric_text", lambda path, mode: "[verse]\nla")
    wf, _ = RC.workflow(cover_args(guide_json(tmp_path, {"meter": "6/8", "ace_timesignature": "6"})), 1, "t")
    enc = wf["2"]["inputs"]
    assert enc["timesignature"] == "6" and enc["tags"].endswith("in 6/8")
    wf, _ = RC.workflow(cover_args(guide_json(tmp_path, {})), 1, "t")    # an old guide: 4, caption unchanged
    assert wf["2"]["inputs"]["timesignature"] == "4"
    assert wf["2"]["inputs"]["tags"] == C.caption("capA_dry", 96)


def test_run_ace_encoder_takes_the_time_signature():
    a = SimpleNamespace(caption="capA_dry", song=next(iter(C.SONGS)))
    enc = RA.encoder(a, 1, "la", 96, 30.0, "C major", False, meter="3/4", timesignature="3")["inputs"]
    assert enc["timesignature"] == "3" and enc["tags"].endswith("in 3/4")
    enc = RA.encoder(a, 1, "la", 96, 30.0, "C major", False)["inputs"]
    assert enc["timesignature"] == "4" and enc["tags"] == C.caption("capA_dry", 96)
