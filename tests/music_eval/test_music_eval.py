"""Synthetic-signal tests for scripts/music_eval (no separation, ASR or learned models).

    bash scripts/music_eval/uvrun.sh python -m pytest -q tests/music_eval
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.music_eval import completeness as C
from scripts.music_eval import gates as G
from scripts.music_eval import pitch as P
from scripts.music_eval import spectral as S
from scripts.music_eval.audio import asr_chunks, vocal_segments
from scripts.music_eval.textnorm import hallucinated, lyric_lines, normalise, recall

SR = 44100


def tone(f0, dur, sr=SR, harm=8, noise=0.0, seed=0):
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, harm + 1) if f0 * k < sr / 2)
    rng = np.random.default_rng(seed)
    return (0.2 * y / np.max(np.abs(y)) + noise * rng.standard_normal(len(t))).astype(np.float32)


# --- text ---------------------------------------------------------------------------------------------------

def test_lyric_lines_strips_marks_and_tags(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("# c\nlang: en\n[verse]\nIn the d+ark mu-s+e-um h+alls\n\n[Verse 1 - soft]\nst+ead-y, s+ure\n",
                 encoding="utf-8")
    assert lyric_lines(p) == ["In the dark museum halls", "steady, sure"]


def test_normalise_ru_yo_and_punct():
    assert normalise("Ёлка, «Я жив» - говорят.", "ru") == ["елка", "я", "жив", "говорят"]


def test_recall_multiset():
    assert recall(["a", "a", "b"], ["a", "b"]) == pytest.approx(2 / 3)


def test_hallucination_markers_and_script():
    assert hallucinated(normalise("Субтитры сделал DimaTorzok", "ru"), "ru")
    assert hallucinated(["la"] * 10)
    assert hallucinated(["hello", "world"], "ru") == "wrong script"
    assert hallucinated(normalise("в тёмных залах музея", "ru"), "ru") is None


# --- completeness -----------------------------------------------------------------------------------------

LINES = [s.split() for s in ("in the dark museum halls the kiosks softly glow",
                             "every heartbeat says im alive steady sure and slow",
                             "light the halls like a new year tree",
                             "one button and the rooms wake up for me")]


def test_completeness_clean():
    r = C.analyse(LINES, [w for ln in LINES for w in ln])
    assert (r["skipped_lines"], r["repeated_lines"], r["garbled_lines"]) == (0, 0, 0)


def test_completeness_skip_and_repeat():
    hyp = LINES[0] + LINES[2] + LINES[2] + LINES[3]
    r = C.analyse(LINES, hyp)
    assert r["skipped_lines"] == 1 and r["lines"][1]["status"] == "skipped"
    assert r["repeated_lines"] == 1 and r["repeats"][0]["line"] == 2


def test_completeness_fuzzy_asr_errors_still_ok():
    hyp = [w if i % 4 else w[:-1] + "x" for i, w in enumerate(w for ln in LINES for w in ln)]
    r = C.analyse(LINES, hyp)
    assert r["skipped_lines"] == 0


# --- segments ---------------------------------------------------------------------------------------------

def test_vocal_segments_and_gaps():
    y = np.concatenate([tone(220, 2), np.zeros(SR * 5, np.float32), tone(220, 2)])
    segs = vocal_segments(y, SR)
    assert len(segs) == 2 and abs(segs[1][0] - segs[0][1] - 5) < 0.1
    st = S.structure(segs, y, SR)
    assert st["longest_vocal_gap_s"] == pytest.approx(5, abs=0.1)
    assert st["longest_dead_air_s"] == pytest.approx(5, abs=0.2)


def test_asr_chunks_no_overlap_and_max_len():
    ch = asr_chunks([(0, 5), (5.5, 9), (20, 70)], 80.0, max_len=20)
    assert all(b - a <= 20 + 0.5 for a, b in ch)
    assert all(ch[i][1] <= ch[i + 1][0] for i in range(len(ch) - 1))


# --- register / melody ------------------------------------------------------------------------------------

def _f0_from_notes(notes, dur, shift=0.0):
    n = int(dur / P.HOP_S)
    c = P.score_contour(notes, n, P.HOP_S) + shift
    return 440 * 2 ** ((c - 69) / 12)


NOTES = [(1 + 0.5 * i, 1.45 + 0.5 * i, p) for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 64, 60] * 3)]


def test_register_percentiles():
    r = P.register(_f0_from_notes(NOTES, 20))
    assert r["f0_median_midi"] == pytest.approx(64, abs=1) and r["f0_p95_midi"] <= 67.1


def test_melody_exact_and_shifts():
    good = P.melody(_f0_from_notes(NOTES, 20), NOTES)
    assert good["pitch_acc_50c"] > 0.95 and good["transpose_st"] == 0 and good["onset_f1_100ms"] > 0.9
    up3 = P.melody(_f0_from_notes(NOTES, 20, 3), NOTES)
    assert up3["transpose_st"] == 3 and up3["pitch_acc_50c"] < 0.1 and up3["pitch_acc_50c_transp"] > 0.9
    oct_ = P.melody(_f0_from_notes(NOTES, 20, 12), NOTES)
    assert oct_["pitch_acc_50c"] < 0.1 and oct_["chroma_acc_50c"] > 0.9


def test_melody_shuffled_notes_fail_chance_corrected_dtw():
    """Regression for review finding 2: the right notes in the wrong order reached DTW accuracy 0.50-0.70."""
    rng = np.random.default_rng(3)
    pitches = [p for *_, p in NOTES]
    for _ in range(5):
        other = [(a, b, int(q)) for (a, b, _), q in zip(NOTES, rng.permutation(pitches))]
        r = P.melody(_f0_from_notes(other, 20), NOTES)
        assert r["pitch_acc_50c"] < 0.45 and r["dtw_kappa"] < 0.5


def test_melody_exact_performance_has_high_dtw_kappa():
    r = P.melody(_f0_from_notes(NOTES, 20), NOTES)
    assert r["dtw_kappa"] > 0.9


def test_melody_wrong_tune_scores_low():
    rng = np.random.default_rng(1)
    other = [(a, b, int(rng.integers(55, 75))) for a, b, _ in NOTES]
    assert P.melody(_f0_from_notes(other, 20), NOTES)["pitch_acc_50c"] < 0.5


def test_melody_tempo_stretch_recovered_by_dtw():
    stretched = [(a * 1.1, b * 1.1, p) for a, b, p in NOTES]
    r = P.melody(_f0_from_notes(stretched, 22), NOTES)
    assert r["pitch_acc_50c"] < 0.6                      # offset-only: a 10 % slower take does not line up
    assert r["dtw_acc_transp"] > 0.8 and r["dtw_kappa"] > 0.5


# --- room / timbre / clicks -------------------------------------------------------------------------------

def _phrases(tail_s):
    out = []
    for _ in range(4):
        ph = tone(220, 1.0)
        if tail_s:
            t = np.arange(int(tail_s * SR)) / SR
            ph = np.concatenate([ph, tone(220, tail_s)[: len(t)] * np.exp(-t / (tail_s / 6.9))])
        out += [ph, np.zeros(int(1.5 * SR), np.float32)]
    return np.concatenate(out)


def test_room_decay_grows_with_tail():
    dry, wet = _phrases(0), _phrases(1.0)
    rd = S.room(dry, vocal_segments(dry, SR), SR)
    rw = S.room(wet, vocal_segments(wet, SR), SR)
    assert rd["decay_ms"] < 100 and rw["decay_ms"] > 250


def test_timbre_hnr_drops_with_noise_and_comb_raises_ringing():
    clean = tone(220, 3, harm=40)
    noisy = tone(220, 3, harm=40, noise=0.02)
    f0 = np.full(300, 220.0)
    a, b = S.timbre(clean, f0, SR), S.timbre(noisy, f0, SR)
    assert a["hf_hnr_db"] > b["hf_hnr_db"]


def test_clicks_gated():
    y = tone(220, 4, noise=0.001)
    y2 = y.copy()
    for t in (1.0, 2.0, 3.0):
        y2[int(t * SR)] += 0.8
    assert len(S.clicks(y, SR)) == 0
    assert len(S.clicks(y2, SR)) == 3


# --- gates ------------------------------------------------------------------------------------------------

def test_gates_skip_missing_and_language():
    res = {"lang": "ru", "dims": {"intelligibility": {"word_recall": 0.5}, "artifacts": {"clicks": 0}}}
    g = G.check(res)
    assert "intelligibility_en" not in g["checks"] and g["failed"] == ["intelligibility_ru"]
    assert "melody_pitch" not in g["checks"]


def test_pick_vocal_not_fooled_by_model_name():
    from scripts.music_eval.audio import pick_vocal
    files = ["in_(Instrumental)_vocals_mel_band_roformer.flac", "in_(Vocals)_vocals_mel_band_roformer.flac"]
    assert pick_vocal(files) == files[1]


def test_thank_you_for_watching_is_hallucination():
    assert hallucinated(normalise("Thank you for watching!", "en"), "en")


def test_start_flags_quiet_late_opening():
    loud = tone(220, 60)
    quiet_head = np.concatenate([0.1 * tone(220, 40), tone(220, 60)])
    segs_l = vocal_segments(loud, SR)
    a = S.start(loud, loud, segs_l, SR)
    b = S.start(quiet_head, quiet_head, vocal_segments(quiet_head, SR), SR)
    assert a["start_mix_rel_db_40"] > -1.5
    assert b["start_mix_rel_db_40"] < a["start_mix_rel_db_40"] - 15
    late = np.concatenate([np.zeros(SR * 20, np.float32), tone(220, 60)])
    assert S.start(late, late, vocal_segments(late, SR), SR)["first_vocal_s"] == pytest.approx(20, abs=0.2)


def test_room_late_reverb_is_resolved_in_time():
    dry_part = _phrases(0)
    wet_part = _phrases(1.0)
    y = np.concatenate([dry_part, dry_part, wet_part])
    r = S.room(y, vocal_segments(y, SR), SR)
    assert r["decay_ms_early"] < 100 and r["decay_ms_late"] > 250 and r["decay_late_minus_early_ms"] > 150


# --- regressions from the code review (exp_output/music_eval/review/findings.md) ----------------------------

def test_review1_slightly_flat_vocal_keeps_key():
    r = P.melody(_f0_from_notes(NOTES, 20, -0.02), NOTES)
    assert r["transpose_st"] == 0 and r["pitch_acc_50c_transp"] > 0.95


def test_review1_octave_plus_fifth_transposition_in_range():
    r = P.melody(_f0_from_notes(NOTES, 20, 17), NOTES)
    assert r["transpose_st"] == 17 and r["pitch_acc_50c_transp"] > 0.9


def test_review3_batch_reuse_keys_on_inputs(tmp_path):
    from scripts.music_eval.evaluate import inputs_key
    a = tmp_path / "a.wav"; a.write_bytes(b"x")
    ly = tmp_path / "l.txt"; ly.write_text("la", encoding="utf-8")
    assert inputs_key(str(a), "en", None, None, None) != inputs_key(str(a), "en", str(ly), None, None)
    assert inputs_key(str(a), "en", str(ly), None, None) != inputs_key(str(a), "ru", str(ly), None, None)


def test_review4_no_vocal_fails_gates():
    mix = tone(110, 60)
    st = S.structure([], mix, SR)
    sv = S.start(mix, np.zeros_like(mix), [], SR)
    res = {"lang": None, "dims": {"structure": st, "start": sv}}
    g = G.check(res)
    assert "vocal_present" in g["failed"] and "first_vocal" in g["failed"]


def test_review5_room_tail_not_drifting_late_in_song():
    y = np.concatenate([np.zeros(SR * 160, np.float32), _phrases(0)])
    r = S.room(y, vocal_segments(y, SR), SR)
    assert r["tail_db"] is not None and r["tail_db"] < -40


def test_review6_fillers_between_words_are_not_a_repeat():
    hyp = []
    for w in LINES[0] + LINES[1] + LINES[2] + LINES[3]:
        hyp += [w, "uh"]
    assert C.analyse(LINES, hyp)["repeated_lines"] == 0


def test_review8_legato_glide_gives_onsets():
    n = int(12 / P.HOP_S)
    t = np.arange(n) * P.HOP_S
    target = np.array([60 + 2 * (int(x // 0.5) % 4) for x in t], float)
    glide = target.copy()
    for i in range(1, n):                                   # 40 ms glides between notes, steps < 0.7 st per frame
        glide[i] = glide[i - 1] + np.clip(target[i] - glide[i - 1], -0.5, 0.5)
    on = P._onsets_from_f0(glide, P.HOP_S)
    assert len(on) >= 18


def test_review9_child_env_isolated():
    from scripts.music_eval import aesthetics as AE
    import os
    os.environ["VIRTUAL_ENV"] = "/x"
    assert "VIRTUAL_ENV" not in AE._child_env()
    assert "--isolated" in AE.AUDIOBOX_CMD and "--isolated" in AE.SONGEVAL_CMD


def test_review10_wordless_line_not_skipped():
    r = C.analyse(LINES + [[]], [w for ln in LINES for w in ln])
    assert r["skipped_lines"] == 0


def test_review12_refrain_in_lyrics_not_hallucination():
    words = ["umka"] * 10
    assert hallucinated(words, "en") and hallucinated(words, "en", {"umka"}) is None


def test_dead_air_internal_vs_trailing():
    y = np.concatenate([tone(220, 3), np.zeros(SR * 4, np.float32), tone(220, 3), np.zeros(SR * 6, np.float32)])
    st = S.structure(vocal_segments(y, SR), y, SR)
    assert st["longest_dead_air_s"] == pytest.approx(4, abs=0.2) and st["trailing_silence_s"] == pytest.approx(6, abs=0.2)


def test_gate_tiers_and_quality_failures():
    from scripts.music_eval.gates import check
    res = {"lang": "en", "dims": {"completeness": {"skipped_lines": 1, "repeated_lines": 0},
                                  "timbre": {"peak_ringing_db": 19.3, "hf_hnr_db": 5.0},
                                  "room": {"decay_ms": 240, "decay_ms_late": 551}}}
    g = check(res)
    assert set(g["failed"]) == {"no_skipped_line", "metallic_ringing", "reverb_late"}
    assert set(g["failed_quality"]) == {"metallic_ringing", "reverb_late"}
    assert g["checks"]["no_skipped_line"]["tier"] == "content"


def test_review_v14_clicks_at_block_edges_and_tail():
    rng = np.random.default_rng(1)
    n = 40 * 2048
    t = np.arange(n + 1500) / SR
    y = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    for i in (5 * 2048 + 0, 9 * 2048 + 10, 14 * 2048 + 23, 39 * 2048 + 100, n + 700):
        y[i] += 0.6
    assert len(S.clicks(y, SR)) == 5


def test_review_v14_all_silent_structure():
    y = np.zeros(SR * 10, np.float32)
    st = S.structure(vocal_segments(y, SR), y, SR)
    assert st["trailing_silence_s"] == 0 and st["leading_silence_s"] == pytest.approx(10, abs=0.1)
