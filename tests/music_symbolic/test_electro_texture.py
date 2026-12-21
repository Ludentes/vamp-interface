"""The electro_swing accompaniment texture, the drum stem and the guide's electro mode (design
docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Testing*, Accompaniment).

uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with mido \
    python -I -m pytest tests/music_symbolic -q
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_symbolic import accomp, drums  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

DRAFTS = {
    "en_S2": REPO / "data/song_spec/drafts/staged/en_S2.abc",
    "ru_S3": REPO / "data/song_spec/drafts/staged/ru_S3.abc",
    "en_s5": REPO / "data/song_spec/drafts/yue2/en_s5.abc",   # has an instrumental melody (YuE2 "Ins")
}


@pytest.fixture(scope="module", params=list(DRAFTS))
def song(request):
    spec = load_draft(DRAFTS[request.param])
    spec.style = "electro_swing"
    return build_song(spec)


def test_style_survives_build_song(song):
    assert song.spec.style == "electro_swing"


def test_kick_on_every_beat_clap_on_2_and_4(song):
    hits = accomp.drum_hits(song)
    kicks = sorted(t for t, k in hits if k == "kick")
    claps = sorted(t for t, k in hits if k == "clap")
    assert kicks == [float(q) for q in range(int(song.end_q))]
    for t in claps:
        bar = song.spec.bar_at(t)
        assert t - bar[0] in (1.0, 3.0)
    assert len(claps) == 2 * len(song.spec.bars)


def test_stabs_only_on_the_and_of_2_and_4(song):
    notes = accomp.electro_swing(song)
    stabs = [n for n in notes if n.role == "stab"]
    assert stabs
    for n in stabs:
        bar = song.spec.bar_at(n.onset)
        assert n.onset - bar[0] in accomp.ES_STAB_OFFSETS


# The stab-clash check lives in test_electro_build.py::test_rendered_stabs_do_not_clash_with_the_melody: it reads
# the rendered MIDI and uses its own interval rule (the one here reused accomp.clashes and melody_at, the
# code it checked: code review of the electro-swing branch).


def test_bass_in_range_and_pattern(song):
    notes = accomp.electro_swing(song)
    lo, hi = accomp.ES_BASS_RANGE
    bass = [n for n in notes if n.hand == "LH"]
    assert bass and all(lo <= n.pitch <= hi for n in bass)
    spans = accomp.chord_spans(song.chords, song.end_q)
    last = spans[-1][0]
    for n in bass:
        if n.role == "final":
            continue
        c = next(c for s, e, c in spans if s - 1e-9 <= n.onset < e - 1e-9)
        off = n.onset - song.spec.bar_at(n.onset)[0]
        assert off in (0.0, 2.0, 3.5)
        want = {0.0: 0, 2.0: 7, 3.5: 0}[off]
        assert (n.pitch - c.root - want) % 12 == 0
        assert n.onset < last


def test_rules_hold_and_report(song):
    notes = accomp.electro_swing(song)
    rules = accomp.check_rules_electro(song, notes, accomp.drum_hits(song))
    assert accomp.rules_broken_electro(rules) == [], rules
    assert rules["kicks"] == int(song.end_q)


def test_rule_check_catches_a_misplaced_stab_and_a_missing_kick(song):
    notes = accomp.electro_swing(song)
    hits = accomp.drum_hits(song)
    bad = notes + [accomp.PNote(0.5, 60, 0.25, 60, "RH", "stab")]
    r = accomp.check_rules_electro(song, bad, [h for h in hits if h != (0.0, "kick")])
    assert {"stabs_off_grid", "beats_without_kick"} <= set(accomp.rules_broken_electro(r))


def test_texture_by_style():
    assert accomp.texture_for("common_practice") == "nocturne"
    assert accomp.texture_for("electro_swing") == "electro_swing"
    # the jazz styles' textures are built now, in the pattern engine (plan Task 40)
    assert accomp.texture_for("jazz_standard") == "jazz_swing"
    with pytest.raises(ValueError, match="no accompaniment texture for style 'no_such_style'"):
        accomp.texture_for("no_such_style")


def test_nocturne_unchanged_for_common_practice():
    """The default texture is the nocturne, note for note (a common-practice song never reaches the electro code)."""
    sg = build_song(load_draft(DRAFTS["en_S2"]))
    assert sg.spec.style == "common_practice"
    notes = accomp.accompaniment(sg)
    assert {n.role for n in notes} <= {"bass", "arp", "support", "melody", "final"}


# ---------------------------------------------------------------- drum stem
def test_drum_stem_onset_count(song):
    sr = 22050
    beat_s = 60.0 / 125
    hits = accomp.drum_hits(song)
    total = int((song.end_q * beat_s + 1.0) * sr)
    y = drums.render(hits, lambda q: q * beat_s, sr, total)
    # kick and clap together on 2 and 4 are one onset: one per beat
    assert drums.onset_count(y, sr) == len({t for t, _ in hits}) == int(song.end_q)


def test_drum_render_is_deterministic_and_bounded():
    sr = 22050
    a = drums.render([(0.0, "kick"), (1.0, "clap"), (1.0, "kick")], lambda q: q * 0.5, sr, sr)
    b = drums.render([(0.0, "kick"), (1.0, "clap"), (1.0, "kick")], lambda q: q * 0.5, sr, sr)
    assert np.array_equal(a, b) and np.max(np.abs(a)) < 2.0
    assert drums.onset_count(a, sr) == 2


# ---------------------------------------------------------------- build: the style selects the texture
def _electro_draft(tmp_path, style="electro_swing"):
    for ext in (".abc", ".lyrics.json"):
        shutil.copy(DRAFTS["en_S2"].with_suffix(ext), tmp_path / f"es{ext}")
    side = json.loads((tmp_path / "es.lyrics.json").read_text())
    side["style"] = style
    (tmp_path / "es.lyrics.json").write_text(json.dumps(side))
    return tmp_path / "es.abc"


def _ctx(draft, out, **kw):
    from scripts.music_symbolic.build import Ctx
    a = SimpleNamespace(no_breaths=False, transpose=None, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo="phrase", seed=0)
    a.__dict__.update(kw)
    return Ctx(draft, out, a)


def test_build_score_stage_uses_the_drafts_style(tmp_path):
    from scripts.music_symbolic import build
    ctx = _ctx(_electro_draft(tmp_path), tmp_path / "out")
    res = build.stage_score(ctx)
    log = ctx.read_log("score")
    assert log["style"] == "electro_swing" and log["texture"] == "electro_swing"
    assert res["rules"]["texture"] == "electro_swing"
    assert {a["role"] for a in log["accompaniment"]} <= {"bass", "stab", "melody", "final"}
    assert len([d for d in log["drums"] if d["kind"] == "kick"]) == res["rules"]["kicks"]
    import miditoolkit as mt
    m = mt.MidiFile(str(ctx.out / "midi" / "piano_score.mid"))
    assert not [c for c in m.instruments[0].control_changes if c.number == 64]     # no pedal
    # the performance stage passes the score MIDI through (no Pianist Transformer)
    build.stage_perform(ctx)
    assert (ctx.out / "midi" / "piano_mapped.mid").read_bytes() == (ctx.out / "midi" / "piano_score.mid").read_bytes()
    assert "skipped" in ctx.read_log("perform")


def test_build_score_stage_default_is_the_nocturne(tmp_path):
    from scripts.music_symbolic import build
    ctx = _ctx(_electro_draft(tmp_path, "common_practice"), tmp_path / "out")
    build.stage_score(ctx)
    log = ctx.read_log("score")
    assert log["texture"] == "nocturne" and log["drums"] == []


def test_build_refuses_a_style_without_a_texture(tmp_path, monkeypatch):
    from scripts.music_spec import styles
    from scripts.music_symbolic import build
    # Style.texture names the texture (Task 28): this style names one the renderer has not built (jazz_swing was
    # that example until the pattern engine built it, plan Task 40)
    monkeypatch.setitem(styles.STYLES, "jazz_standard", dataclasses.replace(styles.COMMON_PRACTICE, name="jazz_standard",
                                                                            texture="tango"))
    ctx = _ctx(_electro_draft(tmp_path, "jazz_standard"), tmp_path / "out")
    with pytest.raises(ValueError, match="no accompaniment texture for style 'jazz_standard'"):
        build.stage_score(ctx)


# ---------------------------------------------------------------- guide --acc electro
def test_guide_electro_drums_sit_6_db_under_the_vocal():
    from scripts.music_symbolic import guide
    sr = guide.SR
    score = {"bpm": 120, "drums": [{"onset_q": float(q), "kind": "kick"} for q in range(16)]
             + [{"onset_q": float(q), "kind": "clap"} for q in (1, 3, 5, 7, 9, 11, 13, 15)]}
    total = 9 * sr
    rng = np.random.default_rng(0)
    v = 0.3 * rng.standard_normal(total)
    notes = [(0.5, 7.5, 60)]
    d = guide.electro_drums(score, notes, v, 0.0, total)
    a, b = int(0.5 * sr), int(7.5 * sr)
    assert 20 * np.log10(guide.rms(d[a:b]) / guide.rms(v[a:b])) == pytest.approx(-6.0, abs=1e-6)


def test_guide_wrapper_still_exposes_the_old_names():
    sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
    try:
        import render_guides as RG
    finally:
        sys.path.remove(str(REPO / "exp_output/final_v3/scripts"))
    from scripts.music_symbolic import guide
    assert RG.steady is guide.steady and RG.midi_notes is guide.midi_notes and RG.main is guide.main
    assert "electro" in guide.ACC_KINDS
