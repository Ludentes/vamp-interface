"""Diction-study additions to scripts/music_symbolic: tessitura transposition rule, vocal settings (consonant
offsets, unreduced RU vowels), the plate reverb IR and the EN lexicon entries for the umka_v2 lyrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_symbolic import stress, voice  # noqa: E402
from scripts.music_symbolic.score import TESSITURA_MEDIAN, choose_transpose  # noqa: E402


# ---------------------------------------------------------------- tessitura rule
def test_tessitura_rule_aims_the_median():
    # ru_s5 as rendered before: C4..F5, median A4 -> median E4 is 5 down
    p = [60, 65, 67, 69, 69, 69, 72, 77]
    assert choose_transpose(p, target_median=64) == -5
    assert choose_transpose(p, target_median=60) == -9
    # without a target: the old smallest-shift rule
    assert choose_transpose(p) == 0


def test_tessitura_rule_keeps_the_range():
    # a target that would push the lowest note under C3 stops at the floor
    p = [50, 60, 62, 64, 74]
    assert choose_transpose(p, low=48, high=77, target_median=50) == -2
    assert min(p) + choose_transpose(p, low=48, high=77, target_median=50) >= 48
    # tie: down preferred
    assert choose_transpose([60, 61], target_median=60) in (-1, 0)
    with pytest.raises(ValueError):
        choose_transpose([40, 80], target_median=60)


def test_default_tessitura_is_set():
    assert TESSITURA_MEDIAN is not None and 55 <= TESSITURA_MEDIAN <= 69


# ---------------------------------------------------------------- consonant offsets
def _note(i, ms, end, ticks, phs):
    return {"index": i, "note_ms": ms, "note_end_ms": end, "dur_ticks": ticks,
            "phonemes": [{"Phoneme": p, "PhonemeIndex": k, "PositionMs": a, "DurationMs": d}
                         for k, (p, a, d) in enumerate(phs)]}


VOW = {"ru/a", "ru/o", "ru/u"}


def test_consonant_offsets_lengthen_voiced_into_previous_vowel():
    # "a | z a": vowel 0-400 ms, z 400-460 (60 ms), vowel from 460 on its note
    ph = {"notes": [_note(0, 0, 460, 460, [("ru/a", 0, 400)]),
                    _note(1, 460, 900, 440, [("ru/z", 400, 60), ("ru/a", 460, 440)])]}
    offs = voice.consonant_offsets(ph, VOW, 140, voice.RU_VOICED)
    assert len(offs) == 1
    o = offs[0]
    assert o["note"] == 1 and o["index"] == 0 and o["symbol"] == "ru/z"
    assert o["offset"] == -80          # 1 tick per ms here: starts 80 ms earlier, ends at the vowel as before
    assert o["to_ms"] == 140


def test_consonant_offsets_respect_vowel_keep_and_skip_voiceless():
    ph = {"notes": [_note(0, 0, 150, 150, [("ru/a", 0, 100)]),
                    _note(1, 150, 500, 350, [("ru/z", 100, 50), ("ru/a", 150, 350)])]}
    offs = voice.consonant_offsets(ph, VOW, 200, voice.RU_VOICED)
    # the vowel (100 ms) gives at most min(45%, 100-70) = 30 ms
    assert offs[0]["offset"] == -30
    ph2 = {"notes": [_note(0, 0, 460, 460, [("ru/a", 0, 400)]),
                     _note(1, 460, 900, 440, [("ru/s", 400, 60), ("ru/a", 460, 440)])]}
    assert voice.consonant_offsets(ph2, VOW, 140, voice.RU_VOICED) == []
    assert len(voice.consonant_offsets(ph2, VOW, 140, None)) == 1


def test_consonant_offsets_cluster_keeps_order():
    # "a | z v u": both voiced, 50 ms each
    ph = {"notes": [_note(0, 0, 500, 500, [("ru/a", 0, 400)]),
                    _note(1, 500, 900, 400, [("ru/z", 400, 50), ("ru/v", 450, 50), ("ru/u", 500, 400)])]}
    offs = {o["symbol"]: o for o in voice.consonant_offsets(ph, VOW, 100, voice.RU_VOICED)}
    # cluster grows from 100 to 200 ms, ending at 500: z 300-400, v 400-500
    assert offs["ru/z"]["offset"] == -100 and offs["ru/v"]["offset"] == -50


def test_consonant_offsets_leave_word_final_and_phrase_initial():
    ph = {"notes": [_note(0, 0, 400, 400, [("ru/z", -60, 60), ("ru/a", 0, 300), ("ru/d", 300, 60)]),
                    _note(1, 400, 800, 400, [("AP", 400, 300)])]}
    assert voice.consonant_offsets(ph, VOW, 150, voice.RU_VOICED) == []


# ---------------------------------------------------------------- unreduced RU vowels
def test_unreduce_hints_sings_unstressed_vowels_as_written():
    W = SimpleNamespace
    song = SimpleNamespace(words=[
        W(index=0, syllables=["го", "во", "рят"], stress=2),
        W(index=1, syllables=["му", "зы", "ка"], stress=0),
        W(index=2, syllables=["жив"], stress=None)])
    eff = {0: ["ru/g", "ru/A", "ru/v", "ru/A", "ru/rj", "ru/a", "ru/t"],
           1: ["ru/m", "ru/u", "ru/z", "ru/Y", "ru/k", "ru/a"],
           2: ["ru/zh", "ru/y", "ru/f"]}
    vowels = {"ru/a", "ru/A", "ru/o", "ru/u", "ru/Y", "ru/y", "ru/e", "ru/E", "ru/i"}
    h = voice.unreduce_hints(song, eff, {}, vowels)
    assert h[0] == "ru/g ru/o ru/v ru/o ru/rj ru/a ru/t"
    assert h[1] == "ru/m ru/u ru/z ru/y ru/k ru/a"
    assert 2 not in h


def test_load_settings(tmp_path):
    assert voice.load_settings(None, "ru") == voice.VoiceSettings(**voice.DEFAULTS["ru"])
    p = tmp_path / "v.json"
    p.write_text(json.dumps({"ru": {"curves": {"tenc": 20}}, "en": {"consonant_min_ms": 90}}))
    assert voice.load_settings(p, "ru").curves == {"tenc": 20}
    assert voice.load_settings(p, "en").consonant_min_ms == 90
    p.write_text(json.dumps({"unreduce": True}))
    assert voice.load_settings(p, "ru").unreduce is True


# ---------------------------------------------------------------- reverb
def test_plate_ir_decay_and_determinism():
    from scripts.music_symbolic.stages_audio import SR, plate_ir
    ir = plate_ir(1.0)
    assert ir.shape[0] == 2 and np.allclose(ir, plate_ir(1.0))
    assert np.isclose(np.sum(ir[0] ** 2), 1.0, atol=1e-3)
    e = ir[0] ** 2
    early = e[: int(0.1 * SR)].mean()
    late = e[int(0.9 * SR): int(1.0 * SR)].mean()
    assert 10 * np.log10(late / early) < -45   # ~-54 dB between 0.05 s and 0.95 s at RT60 1 s
    assert abs(np.corrcoef(ir[0], ir[1])[0, 1]) < 0.1


# ---------------------------------------------------------------- EN lexicon
def test_umka_in_en_lexicon():
    # Russian «Умка» has /u/: UW1, not AH1 (/ʌ/, "UHM-kuh"); review of 33f720f
    assert stress.en_candidate("umka", 2, 0) == "UW1 M K AH0"
    assert stress.en_candidate("umka's", 2, 0) == "UW1 M K AH0 Z"
    assert stress.arpabet_to_symbols(stress.EN_LEXICON["umka's"]) == ["en/uw", "en/m", "en/k", "en/ah", "en/z"]


def test_qc_click_on_consonant_release_is_not_a_click():
    from scripts.music_symbolic import qc
    ph = {"notes": [{"phonemes": [{"Phoneme": "ru/k", "PositionMs": 36862.0}, {"Phoneme": "ru/a", "PositionMs": 36933.0}]},
                    {"phonemes": [{"Phoneme": "ru/tj", "PositionMs": 44473.0}, {"Phoneme": "ru/i", "PositionMs": 44576.0}]},
                    {"phonemes": [{"Phoneme": "ru/m", "PositionMs": 50000.0}, {"Phoneme": "ru/a", "PositionMs": 50100.0}]}]}
    # A click within ±25 ms of a release (the start of the phoneme after к/ть: 36.933, 44.576) is the consonant;
    # 44.522 is 54 ms before the ть release and 50.05 sits on an м, which has no burst: both still clicks
    # (review of 33f720f: the window was [stop start -150 ms, +30 ms]).
    assert qc.consonant_onsets(ph, [36.920, 44.522, 44.590, 50.05]) == [36.920, 44.590]
    assert qc.onset_phoneme("en/k") and not qc.onset_phoneme("AP") and not qc.onset_phoneme("ru/s")


# ---------------------------------------------------------------- DiffSinger pitch model (guide-pitch P1)
def test_render_edits_default_is_unchanged():
    # default off: the harness edits file keeps exactly the three keys it always had, so default renders stay
    # byte-identical (guide-voice research 2026-12-21, spike P1)
    vs = voice.VoiceSettings(curves={"tenc": -20}, note_exp={"clr": 4})
    e = voice.render_edits(vs, [{"note": 1, "index": 0, "offset": -5}])
    assert list(e) == ["curves", "note_exp", "offsets"]
    assert e == {"curves": {"tenc": -20}, "note_exp": {"clr": 4}, "offsets": [{"note": 1, "index": 0, "offset": -5}]}
    assert "load_rendered_pitch" not in vs.as_dict()


def test_render_edits_load_rendered_pitch(tmp_path):
    p = tmp_path / "v.json"
    p.write_text(json.dumps({"singer": "Awata Weak v3", "note_exp": {"clr": 4}, "load_rendered_pitch": True,
                             "curves": {"pexp": 60}}))
    vs = voice.load_settings(p, "en")
    assert vs.load_rendered_pitch is True
    e = voice.render_edits(vs, [])
    assert e["load_rendered_pitch"] is True and e["curves"] == {"pexp": 60}
    assert vs.as_dict()["load_rendered_pitch"] is True
    # defaults and presets keep it off
    assert voice.load_settings(None, "en").load_rendered_pitch is False
    assert voice.load_settings("v1", "ru").load_rendered_pitch is False


def test_pitch_vowels_default_absent():
    # off unless asked: neither the edits file nor the build log gains a key
    vs = voice.VoiceSettings(curves={"pexp": 100}, load_rendered_pitch=True)
    assert vs.pitch_vowels == []
    assert "pitch_vowels" not in voice.render_edits(vs, [])
    assert "pitch_vowels" not in vs.as_dict()


def test_pitch_vowels_written_with_rendered_pitch(tmp_path):
    # Awata's pitch-model dictionary types ru/x and ru/y as consonants (the RU duration dictionary: vowels), so notes
    # whose vowel is one of them become "rest" notes in the pitch model's timeline (guide_pitch_ru, 2026-12-21)
    p = tmp_path / "v.json"
    p.write_text(json.dumps({"singer": "Awata Weak v3", "load_rendered_pitch": True, "curves": {"pexp": 100},
                             "pitch_vowels": ["ru/x", "ru/y"]}))
    vs = voice.load_settings(p, "ru")
    e = voice.render_edits(vs, [])
    assert e["pitch_vowels"] == ["ru/x", "ru/y"] and e["load_rendered_pitch"] is True
    assert vs.as_dict()["pitch_vowels"] == ["ru/x", "ru/y"]


def test_pitch_vowels_need_rendered_pitch():
    # the retyping only acts on the pitch model, which runs only with load_rendered_pitch
    import pytest
    with pytest.raises(ValueError):
        voice.VoiceSettings(pitch_vowels=["ru/x"])


def test_pitch_vowels_must_be_a_list():
    # a bare string from a config file would otherwise become ["r", "u", "/", "x"] (review of edb2e6a)
    import pytest
    for bad in ("ru/x", [""], [None]):
        with pytest.raises(ValueError):
            voice.VoiceSettings(load_rendered_pitch=True, pitch_vowels=bad)
