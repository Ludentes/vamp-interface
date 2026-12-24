"""The build and the guide render the pattern-engine textures with their feel (composer-fundamentals plan Task 40;
design, *Feel*): score.json records the texture and the feel, the written MIDI swings, the downbeat never moves, a push
stays a push; the nocturne (a v3 draft) and the electro build are unchanged.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_texture_build.py -q
The sfizz smoke test is marked render_smoke (deselected by default in pyproject.toml):
     /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic -m render_smoke -q
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests/music_symbolic"))

from test_patterns import FIXTURES, lead  # noqa: E402

from scripts.music_symbolic import build, midi_io, patterns  # noqa: E402

# a blues whose first sung line starts with a push: a syllable on the and of 4 held over the barline
PUSH_LINE = "~:15 the:C4:3 sun:Eb4:2 is:F4:4 low:C4:8"


def _ctx(draft, out, **kw):
    a = SimpleNamespace(no_breaths=False, transpose=None, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo="flat", seed=0)
    a.__dict__.update(kw)
    return build.Ctx(Path(draft), Path(out), a)


def _draft(tmp_path, name, push=False):
    lead(tmp_path, name, **FIXTURES[name])
    if push:
        text = (tmp_path / f"{name}.lead").read_text().splitlines()
        i = next(k for k, ln in enumerate(text) if ln.startswith("~:16 "))
        text[i] = PUSH_LINE
        from scripts.music_spec import compose
        abc, side = compose.build("\n".join(text) + "\n")
        (tmp_path / f"{name}.abc").write_text(abc, encoding="utf-8")
        (tmp_path / f"{name}.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return tmp_path / f"{name}.abc"


@pytest.fixture(scope="module")
def blues_build(tmp_path_factory):
    d = tmp_path_factory.mktemp("blues_build")
    ctx = _ctx(_draft(d, "blues", push=True), d / "out")
    res = build.stage_score(ctx)
    return ctx, res, json.loads((ctx.out / "logs/score.json").read_text())


def test_blues_build_records_texture_and_feel(blues_build):
    ctx, res, log = blues_build
    assert log["texture"] == "blues_shuffle" and log["feel"] == "shuffle"
    assert log["accompaniment_rules"]["feel_ratio"] == 2.0 and log["bpm"] == 80
    assert patterns.rules_broken(res["rules"]) == []
    assert log["drums"] and all(set(h) == {"onset_q", "kind", "vel"} for h in log["drums"])
    assert {h["vel"] for h in log["drums"] if h["kind"] == "snare"} == {110}


def test_written_midi_swings_and_keeps_the_downbeat(blues_build):
    """Boogie eighths in piano_score.mid: on the beat, or at 2/3 of the beat (2:1 shuffle at 80 bpm); every bar's
    downbeat struck."""
    import miditoolkit as mt
    ctx, _, log = blues_build
    m = mt.MidiFile(str(ctx.out / "midi/piano_score.mid"))
    tpb = m.ticks_per_beat
    bass = [n for n in m.instruments[0].notes if n.pitch <= 52]
    phases = {round((n.start % tpb) / tpb, 3) for n in bass}
    assert phases == {0.0, 0.667}
    for b0, blen, _ in ctx.song.spec.bars:
        assert any(n.start == round(b0 * tpb) for n in bass)
    hats = sorted(h["onset_q"] for h in log["drums"] if h["kind"] == "hat")
    assert {round(q % 1, 3) for q in hats} == {0.0, 0.667}


def test_a_pushed_syllable_stays_before_its_beat(blues_build):
    ctx, _, log = blues_build
    push = next(v for v in log["vocal"] if v["kind"] == "word" and v["word"] == 0)
    bar = ctx.song.spec.bar_at(push["onset_q"])
    downbeat = bar[0] + bar[1]
    assert downbeat - 0.5 < push["onset_q"] < downbeat < push["onset_q"] + push["dur_q"]
    assert push["onset_q"] == pytest.approx(downbeat - 1 / 3)          # the and of 4 at two thirds of beat 4


def test_vocal_midi_is_swung_too(blues_build, tmp_path):
    import miditoolkit as mt
    ctx, _, _ = blues_build
    out = tmp_path / "v.mid"
    midi_io.write_vocal_midi(ctx.song.vocal, [(0.0, 80.0)], {}, out, bars=ctx.song.spec.bars)
    m = mt.MidiFile(str(out))
    phases = {round((n.start % m.ticks_per_beat) / m.ticks_per_beat, 3) for i in m.instruments for n in i.notes}
    assert 0.667 in phases and 0.5 not in phases


def test_texture_build_skips_the_pianist_and_keeps_a_flat_tempo(blues_build):
    ctx, _, _ = blues_build
    build.stage_perform(ctx)
    assert "skipped" in ctx.read_log("perform")
    a = ctx.args
    a.tempo = "phrase"
    res = build.stage_tempo(ctx)
    assert res["choice"] == "flat" and res["pedal"].startswith("none")


@pytest.mark.parametrize("name,texture", [("two_five", "jazz_swing"), ("dorian", "soul_jazz_riff")])
def test_other_textures_build(tmp_path, name, texture):
    ctx = _ctx(_draft(tmp_path, name), tmp_path / "out")
    res = build.stage_score(ctx)
    log = ctx.read_log("score")
    assert log["texture"] == texture and patterns.rules_broken(res["rules"]) == []
    assert log["feel"] == {"two_five": "swing", "dorian": "straight"}[name]


def test_swing_build_lays_the_vocal_back_20ms(tmp_path):
    """jazz_standard at 120 bpm: swing ratio 1.46 (report.md line 402), the vocal 20 ms (0.04 quarter) behind the
    straight grid, the band (comp, bass, ride) not delayed: the downbeats of the comp stay on the barline."""
    ctx = _ctx(_draft(tmp_path, "two_five"), tmp_path / "out")
    res = build.stage_score(ctx)
    assert res["rules"]["feel_ratio"] == pytest.approx(1.46) and res["rules"]["vocal_laid_back_ms"] == 20.0
    straight = {round(n.onset, 6) for n in ctx.straight_song.vocal}
    swung = sorted(n.onset for n in ctx.song.vocal)
    beats = sorted(t for t in straight if t % 1 == 0)              # a beat maps to itself, then the lag
    assert beats and all(any(abs(t - (b + 0.04)) < 1e-6 for t in swung) for b in beats)
    log = ctx.read_log("score")
    bars = {round(b0, 6) for b0, _, _ in ctx.song.spec.bars[:-1]}
    assert bars <= {round(h["onset_q"], 6) for h in log["drums"] if h["kind"] == "ride"}


def test_v3_build_log_unchanged(tmp_path):
    """A v3 draft's score.json, parsed, equals the committed build log once the keys added since are removed:
    meter (Task 24), roundtrip_readings (Task 16), feel (this task), and style, texture and drums (the electro-swing
    work; the v3 logs predate it), line_rule (2026-12-24). The musicxml path is compared by file name (the log names its own build dir)."""
    cwd = os.getcwd()
    os.chdir(REPO)       # the committed log names the draft by its repo-relative path
    try:
        ctx = _ctx("data/song_spec/drafts/umka_v3/v3_en_c1.abc", tmp_path / "out", transpose=-10)
        build.stage_score(ctx)
    finally:
        os.chdir(cwd)
    new = json.loads((tmp_path / "out/logs/score.json").read_text())
    old = json.loads((REPO / "exp_output/final_v3/builds/v3_en_c1/logs/score.json").read_text())
    assert new["feel"] == "straight"
    for k in ("meter", "roundtrip_readings", "feel", "style", "texture", "drums", "line_rule"):
        new.pop(k, None)
    new["musicxml"], old["musicxml"] = Path(new["musicxml"]).name, Path(old["musicxml"]).name
    assert new == old


def test_electro_drum_items_keep_two_fields(tmp_path):
    src = REPO / "data/song_spec/drafts/staged/en_S2"
    for ext in (".abc", ".lyrics.json"):
        shutil.copy(src.with_suffix(ext), tmp_path / f"es{ext}")
    side = json.loads((tmp_path / "es.lyrics.json").read_text())
    side["style"] = "electro_swing"
    (tmp_path / "es.lyrics.json").write_text(json.dumps(side))
    ctx = _ctx(tmp_path / "es.abc", tmp_path / "out")
    build.stage_score(ctx)
    log = ctx.read_log("score")
    assert log["drums"] and all(set(h) == {"onset_q", "kind"} for h in log["drums"])
    assert log["feel"] == "straight"


def test_guide_texture_drums_pass_velocity():
    import numpy as np
    from scripts.music_symbolic import guide
    sr = guide.SR
    score = {"bpm": 120, "drums": [{"onset_q": 0.0, "kind": "snare", "vel": 30},
                                   {"onset_q": 2.0, "kind": "snare", "vel": 100}]}
    v = np.ones(3 * sr) * 0.1
    d = guide.texture_drums(score, [(0.0, 2.0, 60)], v, 0.0, 3 * sr)
    a, b = np.max(np.abs(d[: sr // 2])), np.max(np.abs(d[sr: sr + sr // 2]))
    assert a == pytest.approx(0.3 * b, rel=1e-6)
    assert "texture" in guide.ACC_KINDS


# ---------------------------------------------------------------- sfizz smoke (once per slice gate)
@pytest.mark.render_smoke
@pytest.mark.parametrize("name,texture", [("blues", "blues_shuffle"), ("two_five", "jazz_swing"),
                                          ("dorian", "soul_jazz_riff")])
def test_one_bar_per_texture_through_sfizz(tmp_path, name, texture):
    import numpy as np
    import soundfile as sf
    from scripts.music_symbolic import accomp, drums
    from scripts.music_symbolic.score import build_song
    from scripts.music_spec.spec import load_draft
    if not build.SFIZZ.exists() or not build.SALAMANDER.exists():
        pytest.skip("sfizz or the Salamander piano is not installed")
    song = build_song(load_draft(_draft(tmp_path, name)))
    notes, hits = patterns.render(song, texture)
    b0, blen, _ = song.spec.bars[2]                      # the first sung bar
    bar = [accomp.PNote(n.onset - b0, n.pitch, min(n.dur, b0 + blen - n.onset), n.vel, n.hand, n.role)
           for n in notes if b0 - 1e-9 <= n.onset < b0 + blen - 1e-9]
    assert bar
    mid, wav = tmp_path / "bar.mid", tmp_path / "bar.wav"
    midi_io.write_score_midi(bar, [], song.spec.bpm, mid, bars=[(0.0, blen, (4, 4))])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run([str(build.SFIZZ), "--sfz", str(build.SALAMANDER), "--midi", str(mid), "--wav", str(wav),
                    "-s", "44100"], check=True, capture_output=True, env=env, timeout=600)
    y, sr = sf.read(str(wav), always_2d=True)
    assert sr == 44100 and len(y) > 0.5 * sr and np.max(np.abs(y)) > 0.01
    d = drums.render([h for h in hits if b0 - 1e-9 <= h.onset_q < b0 + blen - 1e-9], lambda q: (q - b0) * 60 / song.spec.bpm,
                     sr, int(blen * 60 / song.spec.bpm * sr) + sr)
    assert np.max(np.abs(d)) > 0.05
