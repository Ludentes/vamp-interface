"""Build stages on an electro_swing draft: the rendered stabs against the melody, the tempo stage and the mix stage
with the drum stem. Added after the code review of the electro-swing branch
(exp_output/electro_swing/review/findings.md, *Tests*: the stab-clash test was tautological, stage_tempo and
stage_mix with drums had no test).

uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with mido \
    python -I -m pytest tests/music_symbolic -q
The mix test also needs pedalboard, pyloudnorm and soundfile (add --with pedalboard --with pyloudnorm --with
soundfile); it skips without them.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_symbolic import build  # noqa: E402

DRAFTS = {
    "en_S2": REPO / "data/song_spec/drafts/staged/en_S2.abc",
    "ru_S3": REPO / "data/song_spec/drafts/staged/ru_S3.abc",
    "en_s5": REPO / "data/song_spec/drafts/yue2/en_s5.abc",   # has an instrumental melody (YuE2 "Ins")
}
# written out here, not imported from accomp, so the check does not share the code it checks
CLASH_SEMITONES = {1, 11, 13}   # semitone, major seventh, minor ninth
GAP = 3                         # the stabs stay at least a minor third under the melody (design, build report)
BASS_TOP = 56                   # G#3: the bass line's top (accomp.ES_BASS_RANGE)


def electro_ctx(tmp_path, draft: Path, tempo="phrase") -> build.Ctx:
    for ext in (".abc", ".lyrics.json"):
        shutil.copy(draft.with_suffix(ext), tmp_path / f"es{ext}")
    side = json.loads((tmp_path / "es.lyrics.json").read_text(encoding="utf-8"))
    side["style"] = "electro_swing"
    (tmp_path / "es.lyrics.json").write_text(json.dumps(side), encoding="utf-8")
    a = SimpleNamespace(no_breaths=False, transpose=None, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo=tempo, seed=0, vocal_over_piano_lu=None, reverb="plate")
    return build.Ctx(tmp_path / "es.abc", tmp_path / "out", a)


@pytest.mark.parametrize("name", list(DRAFTS))
def test_rendered_stabs_do_not_clash_with_the_melody(tmp_path, name):
    """Reads the stabs back from the rendered score MIDI (notes on the "and" of 2 and 4, without the bass note and
    the piano's own melody) and checks them against the melody as sung (Song.vocal, built by score.py: the draft
    transposed, shifted by the intro, with the breaths the vocal render takes) plus the piano's melody, over the
    whole stab: no semitone, major seventh or minor ninth with a melody note sounding during it, and the stab
    under the melody. The interval rule, the overlap and the reading of the MIDI are this test's own.
    (The written notes are not the reference: en_S2's B3 at q14-16 is sung to q15.5, then a breath, and the stab
    at q15.5 doubles the B3 that is no longer sounding.)"""
    import miditoolkit as mt
    ctx = electro_ctx(tmp_path, DRAFTS[name])
    try:
        build.stage_score(ctx)
    except RuntimeError as e:  # the build's own rule check (the code under test); the MIDI is written before it
        if "accompaniment rules broken" not in str(e):
            raise
    song = ctx.song
    mid = mt.MidiFile(str(ctx.out / "midi" / "piano_score.mid"))
    tpb = mid.ticks_per_beat
    melody = [(v.onset, v.onset + v.dur, v.pitch) for v in song.vocal if v.kind != "breath"]
    assert [round(a, 6) for a, _, _ in melody] == [round(n.onset, 6) for n in song.spec.notes]  # the same notes
    piano_melody = {(round(t * tpb), p) for t, p, d in song.rh_melody}
    melody += [(t, t + d, p) for t, p, d in song.rh_melody]
    by_onset: dict[int, list] = {}
    for n in mid.instruments[0].notes:
        by_onset.setdefault(n.start, []).append(n)
    stabs = []
    for start, ns in by_onset.items():
        q = start / tpb
        bar = song.spec.bar_at(q)
        if round(q - bar[0], 6) not in (1.5, 3.5):
            continue
        ns = [n for n in ns if (n.start, n.pitch) not in piano_melody]
        if round(q - bar[0], 6) == 3.5:
            # the bass plays the chord root an octave up on the "and" of 4, longer than a stab; stabs may sit
            # below it, so it is found by its pitch class and length, not as the lowest note
            root = song.spec.chord_at(q).root
            bass = [n for n in ns if n.pitch % 12 == root and n.pitch <= BASS_TOP]
            if bass:
                ns.remove(max(bass, key=lambda n: (n.end - n.start, -n.pitch)))
        stabs += ns
    assert len(stabs) > 20, len(stabs)
    for n in stabs:
        s, e = n.start / tpb, (n.end + 1) / tpb
        sounding = [p for a, b, p in melody if a < e - 1e-9 and b > s + 1e-9]
        assert not [p for p in sounding if abs(n.pitch - p) in CLASH_SEMITONES], (s, n.pitch, sounding)
        assert all(n.pitch <= p - GAP for p in sounding), (s, n.pitch, sounding)


def test_tempo_stage_is_flat_without_pedal(tmp_path):
    """stage_tempo on an electro_swing build overrides --tempo phrase to flat, strips every pedal event, and logs
    the flag it overrode (the reviewer's probe test_tempo_stage_electro.py)."""
    import miditoolkit as mt
    ctx = electro_ctx(tmp_path, DRAFTS["en_S2"])
    build.stage_score(ctx)
    build.stage_perform(ctx)
    build.stage_tempo(ctx)
    d = ctx.read_log("tempo")
    assert d["choice"] == "flat" and d["tempo_flag"] == "phrase" and d["pedal"] == "none (electro_swing)"
    m = mt.MidiFile(str(ctx.out / "midi" / "piano.mid"))
    assert len(m.tempo_changes) == 1
    assert not [c for i in m.instruments for c in i.control_changes if c.number == 64]


def test_mix_stage_mixes_the_drum_stem_6_lu_under_the_vocal(tmp_path):
    """stage_mix on an electro_swing build, with stand-in vocal and piano renders (noise over the sung region, a
    quiet sine bed): the drum stem gets its own file, is logged, and sits 6 LU under the processed vocal over the
    sung region."""
    pytest.importorskip("pedalboard")
    pytest.importorskip("pyloudnorm")
    sf = pytest.importorskip("soundfile")
    import numpy as np
    from scripts.music_symbolic import stages_audio
    if shutil.which("ffmpeg") is None:
        pytest.skip("no ffmpeg")
    ctx = electro_ctx(tmp_path, DRAFTS["en_S2"])
    for st in (build.stage_score, build.stage_perform, build.stage_tempo):
        st(ctx)
    n = int((ctx.read_log("tempo")["duration_s"] + 2) * build.SR)
    reg = stages_audio.active_region(ctx, n)
    rng = np.random.default_rng(0)
    v = np.zeros(n, np.float32)
    v[reg] = 0.1 * rng.standard_normal(reg.stop - reg.start).astype(np.float32)
    t = np.arange(n) / build.SR
    p = np.stack([0.02 * np.sin(2 * np.pi * 220 * t)] * 2, 1).astype(np.float32)
    (ctx.out / "audio").mkdir(parents=True, exist_ok=True)
    sf.write(ctx.out / "audio" / "vocal_dry.wav", v, build.SR)
    sf.write(ctx.out / "audio" / "piano_raw.wav", p, build.SR)
    stages_audio.stage_mix(ctx)
    log = ctx.read_log("mix")
    assert log["drums_gain_db"] is not None and log["vocal_over_drums_lu"] == stages_audio.VOCAL_OVER_DRUMS_LU == 6
    stem = ctx.out / "final" / "stems" / "es_drums.flac"
    assert stem.is_file() and str(stem) in log["outputs"]
    d, sr = sf.read(str(stem), always_2d=True)
    assert sr == build.SR
    reg = stages_audio.active_region(ctx, len(d))
    assert log["vocal_lufs_active"] - stages_audio.lufs(d[reg]) == pytest.approx(6.0, abs=0.2)
