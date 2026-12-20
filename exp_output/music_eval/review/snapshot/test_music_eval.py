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


def test_melody_wrong_tune_scores_low():
    rng = np.random.default_rng(1)
    other = [(a, b, int(rng.integers(55, 75))) for a, b, _ in NOTES]
    assert P.melody(_f0_from_notes(other, 20), NOTES)["pitch_acc_50c"] < 0.5


def test_melody_tempo_stretch_recovered_by_dtw():
    stretched = [(a * 1.1, b * 1.1, p) for a, b, p in NOTES]
    r = P.melody(_f0_from_notes(stretched, 22), NOTES)
    assert r["pitch_acc_50c"] > 0.8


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
    assert S.artifacts(y, SR)["clicks"] == 0
    assert S.artifacts(y2, SR)["clicks"] == 3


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
