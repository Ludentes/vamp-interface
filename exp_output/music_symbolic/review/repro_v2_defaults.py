"""Reproductions for the review of 33f720f (symbolic build v2 defaults). Each test asserts the behaviour the
change claims or should have; a FAILING test is the finding. Run:

    bash exp_output/music_symbolic/probes/uvrun.sh --with pytest python -m pytest \
        exp_output/music_symbolic/review/repro_v2_defaults.py -q

See review-v2-defaults.md for the findings these back.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_symbolic import accomp, qc, voice  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

DRAFTS = REPO / "data/song_spec/drafts"
OUT = REPO / "exp_output/music_symbolic"


def _parent_module(rel: str, name: str, tmp_path: Path):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"33f720f^:{rel}"], capture_output=True, text=True,
                         check=True).stdout
    f = tmp_path / f"{name}.py"
    f.write_text(src)
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---- Finding: --voice-config {} does not restore the pre-study render (reproduce.sh says it does)
def test_empty_voice_config_restores_pre_study_render(tmp_path):
    p = tmp_path / "empty.json"
    p.write_text("{}")
    vs = voice.load_settings(p, "ru")
    # reproduce.sh: "rebuild them with --tessitura none --reverb freeverb and an empty --voice-config ({})"
    assert vs.curves == {}, f"empty config still applies {vs.curves}"


# ---- Finding: --tessitura none does not reproduce the v1 accompaniment (accomp.py changed at v1 keys too)
@pytest.mark.parametrize("draft", ["yue2/ru_s5", "yue2/en_s5", "staged/ru_S3", "staged/en_S2"])
def test_v1_rule_reproduces_v1_left_hand(draft, tmp_path):
    old = _parent_module("scripts/music_symbolic/accomp.py", "accomp_parent", tmp_path)
    s = build_song(load_draft(DRAFTS / f"{draft}.abc"), tessitura=None)
    a = [(n.onset, n.pitch, n.dur, n.role) for n in old.left_hand(s)]
    b = [(n.onset, n.pitch, n.dur, n.role) for n in accomp.left_hand(s)]
    assert a == b, f"{len(set(a) ^ set(b))} left-hand notes differ from v1 at the v1 key"


# ---- Finding: resuming a build (--from vocal/mix/qc) recomputes the key with today's default, not the key the
# score stage used. A v1 build dir resumed under the new code gets a different transposition from its piano MIDI.
def test_resumed_build_keeps_the_scored_key():
    from scripts.music_symbolic.build import Ctx
    d = OUT / "ru_s5_v1"
    if not (d / "logs/score.json").exists():
        pytest.skip("ru_s5_v1 build not present")
    scored = json.loads((d / "logs/score.json").read_text())
    args = SimpleNamespace(no_breaths=False, transpose=None)   # a resume without --tessitura (argparse default)
    args.tessitura = "default"
    ctx = Ctx.__new__(Ctx)
    ctx.draft, ctx.out, ctx.args, ctx._song = REPO / scored["draft"], d, args, None
    assert ctx.song.form["transpose_semitones"] == scored["form"]["transpose_semitones"]


# ---- Findings on the qc master-click excusal
def _ph(*items):
    return {"notes": [{"phonemes": [{"Phoneme": p, "PositionMs": ms} for p, ms in items]}]}


def test_excusal_is_bounded():
    # ten clicks, each 100 ms after a т: a render that pops on every т passes the master gate (max 2)
    starts = [(("ru/t"), 1000.0 * k) for k in range(1, 11)]
    times = [k + 0.10 for k in range(1, 11)]
    unexplained = [t for t in times if t not in qc.consonant_onsets(_ph(*starts), times)]
    assert len(unexplained) > qc.THRESHOLDS["master_gated_clicks_max"], "ten clicks, gate cannot fail"


def test_excusal_knows_other_singers_palatal_stops():
    # Awata Weak (a voice candidate built by this commit) spells palatal stops ru/ty, ru/ky, ru/py, ru/by
    for p in ("ru/ty", "ru/ky", "ru/py", "ru/by"):
        assert qc.onset_phoneme(p), p


def test_excusal_window_covers_a_small_part_of_the_song():
    f = OUT / "ru_s5/openutau/vocal.phonemes.json"
    if not f.exists():
        pytest.skip("ru_s5 build not present")
    ph = json.loads(f.read_text())
    allp = [p for n in ph["notes"] for p in n["phonemes"]]
    span = (max(p["PositionMs"] + p["DurationMs"] for p in allp) - min(p["PositionMs"] for p in allp)) / 1000
    t0 = min(p["PositionMs"] for p in allp) / 1000
    grid = [t0 + k * 0.01 for k in range(int(span / 0.01))]
    covered = len(qc.consonant_onsets(ph, grid)) / len(grid)
    # a click at a random sung moment is excused with probability `covered` (measured 0.21 on ru_s5)
    assert covered < 0.05, f"{covered:.0%} of the sung time excuses any click"
