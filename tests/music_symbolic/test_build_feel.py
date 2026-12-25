"""build.py --feel straight: a swinging style played without its swing, and kept so when a build is resumed."""
import json
from pathlib import Path

import pytest

from scripts.music_spec.compose import build as compose
from scripts.music_symbolic import build

REPO = Path(__file__).resolve().parents[2]
LEAD = REPO / "exp_output/pipeline_runs/2026-12-23-jazz/drafts/jazz_ru_v6_hard.lead"


def score(tmp_path, name, *flags):
    abc, side = compose(LEAD.read_text(encoding="utf-8"))
    draft = tmp_path / "song.abc"
    draft.write_text(abc, encoding="utf-8")
    draft.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / name
    build.main([str(draft), "--out", str(out), "--transpose", "-3", "--from", "score", "--to", "score", *flags])
    return draft, out, json.loads((out / "logs/score.json").read_text())


def test_straight_puts_every_off_beat_half_way(tmp_path):
    _, _, swung = score(tmp_path, "swung")
    draft, out, straight = score(tmp_path, "straight", "--feel", "straight")
    assert (swung["feel"], straight["feel"]) == ("swing", "straight")
    sung = [[(v["pitch"], v["syllable"]) for v in s["vocal"]] for s in (swung, straight)]
    assert sung[0] == sung[1] and swung["chords"] == straight["chords"]
    assert {round(v["onset_q"] % 1, 3) for v in straight["vocal"]} <= {0, 0.5}
    assert {round(h["onset_q"] % 1, 3) for h in straight["drums"]} <= {0, 0.5}
    assert any(round(h["onset_q"] % 1, 2) == 0.59 for h in swung["drums"])
    args = build.argparse.Namespace(no_breaths=False, transpose=None, from_stage="mix", feel=None)
    assert build.Ctx(draft, out, args).feel().kind == "straight"      # a resumed build does not swing half the song


def test_a_resumed_build_refuses_another_feel(tmp_path):
    draft, out, _ = score(tmp_path, "swung")
    args = build.argparse.Namespace(no_breaths=False, transpose=None, from_stage="mix", feel="straight")
    with pytest.raises(ValueError, match="score stage used swing"):
        build.Ctx(draft, out, args).song
