"""Deterministic parts of scripts/music_symbolic: song form, words, stress overrides, accompaniment rules,
tempo map, mix gain math, QC text metrics. No OpenUtau, Pianist Transformer or audio needed.

uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with mido \
    python -I -m pytest tests/music_symbolic -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec.harmony import parse_key  # noqa: E402
from scripts.music_spec.spec import load_draft, parse_chord  # noqa: E402
from scripts.music_symbolic import accomp, stress, tempo  # noqa: E402
from scripts.music_symbolic.score import (build_song, choose_transpose, lyric_words, transpose_chord,  # noqa: E402
                                          transpose_key)

DRAFTS = {
    "ru_s5": REPO / "data/song_spec/drafts/yue2/ru_s5.abc",
    "en_s5": REPO / "data/song_spec/drafts/yue2/en_s5.abc",
    "ru_S3": REPO / "data/song_spec/drafts/staged/ru_S3.abc",
    "en_S2": REPO / "data/song_spec/drafts/staged/en_S2.abc",
}


@pytest.fixture(scope="module", params=[(k, t) for k in DRAFTS for t in ("default", None, 57)],
                ids=lambda p: f"{p[0]}-tess{p[1]}")
def song(request):
    name, tess = request.param
    kw = {} if tess == "default" else {"tessitura": tess}
    sg = build_song(load_draft(DRAFTS[name]), **kw)
    sg.draft = DRAFTS[name]
    return sg


# ---------------------------------------------------------------- score / form
def test_transpose_rule():
    assert choose_transpose([67, 84]) == -7          # G4..C6 -> C4..F5
    assert choose_transpose([70, 82]) == -5
    assert choose_transpose([60, 72]) == 0
    assert choose_transpose([40, 50]) == 8           # too low: up
    with pytest.raises(ValueError):
        choose_transpose([40, 80])


def test_transpose_key_and_chord_spelling():
    assert str(transpose_key(parse_key("Am"), -7)) == "Dm"
    assert str(transpose_key(parse_key("Bb"), -5)) == "F"
    assert str(transpose_key(parse_key("Eb"), 0)) == "Eb"
    c = transpose_chord(parse_chord(4.0, "Dm7"), -7, parse_key("Dm"), 0.0)
    assert c.symbol == "Gm7" and c.root == 7
    s = transpose_chord(parse_chord(0.0, "F/A"), -5, parse_key("C"), 8.0)
    assert s.symbol == "C/E" and s.bass == 4 and s.time == 8.0


def test_song_in_singer_range_and_all_lines(song):
    pitches = [v.pitch for v in song.vocal]
    assert 48 <= min(pitches) and max(pitches) <= 77
    assert len(song.line_spans) == len(song.spec.lyrics.lines) == 8
    sung = [v for v in song.vocal if v.kind in ("word", "cont")]
    assert len(sung) == len(song.spec.lyrics.syllables)


def test_vocal_lyrics_convention(song):
    for w in song.words:
        kinds = [song.vocal[i].kind for i in w.notes]
        assert kinds[0] == "word" and song.vocal[w.notes[0]].lyric == w.text
        assert kinds.count("word") == 1
        assert kinds.count("cont") == len(w.syllables) - 1
        for i in w.notes:
            v = song.vocal[i]
            assert v.lyric == {"word": w.text, "cont": "+", "melisma": "+~"}[v.kind]


def test_vocal_notes_do_not_overlap(song):
    for a, b in zip(song.vocal, song.vocal[1:]):
        assert a.onset + a.dur <= b.onset + 1e-9
        assert a.dur > 0


def test_breaths_only_in_rests_or_stolen_from_long_line_ends(song):
    for k, v in enumerate(song.vocal):
        if v.kind == "breath":
            nxt = song.vocal[k + 1]
            assert nxt.kind == "word" and v.pitch == nxt.pitch
            assert abs(v.onset + v.dur - nxt.onset) < 1e-9 and v.dur <= 0.5 + 1e-9


def test_breath_stealing_rule(song):
    """A breath shortens the previous note only when that note had >= 2 q (eighth stolen) or >= 1 q (sixteenth)."""
    plain = build_song(load_draft(song.draft), breaths=False) if hasattr(song, "draft") else None
    if plain is None:
        pytest.skip("song has no draft path")
    orig = {(v.onset, v.word): v.dur for v in plain.vocal if v.kind == "word"}
    for k, v in enumerate(song.vocal):
        if v.kind != "breath" or k == 0:
            continue
        prev = song.vocal[k - 1]
        was = orig.get((prev.onset, prev.word))
        if prev.kind == "word" and was is not None and was - prev.dur > 1e-9:   # stolen
            assert abs(was - prev.dur - v.dur) < 1e-9 and v.dur in (0.5, 0.25)
            assert was >= (2.0 if v.dur == 0.5 else 1.0) - 1e-9
            assert abs(prev.onset + prev.dur - v.onset) < 1e-9


def test_staged_form_adds_intro_and_outro():
    s = build_song(load_draft(DRAFTS["ru_S3"]), tessitura=None)  # the draft's own key
    assert s.intro_q == 8.0 and s.outro_q == 8.0 and s.end_q == 80.0
    assert s.vocal[0].onset >= 8.0 - 0.5
    assert [c.symbol for c in s.chords if c.time >= 72.0][-2:] == ["Abmaj7", "Eb"]
    assert s.rh_melody and all(t < 8.0 for t, _, _ in s.rh_melody)    # the quoted intro melody
    y = build_song(load_draft(DRAFTS["ru_s5"]), tessitura=None)
    assert y.intro_q == 0.0 and y.outro_q == 0.0 and y.transpose == -7


def test_bars_tile_the_song(song):
    t = 0.0
    for start, length, meter in song.spec.bars:
        assert abs(start - t) < 1e-9 and length == 4.0 and meter == (4, 4)
        t += length
    assert abs(t - song.end_q) < 1e-9


def test_lyric_words_stress_marks():
    from scripts.music_spec.lyrics import load_lyrics
    ws = lyric_words(load_lyrics(REPO / "data/song_spec/lyrics/umka.ru.txt"))
    d = {w.text: w for w in ws}
    assert d["даша"].stress == 0 and d["шопена"].stress == 1 and d["спешит"].stress == 1
    assert d["за"].stress is None
    en = {w.text: w for w in lyric_words(load_lyrics(REPO / "data/song_spec/lyrics/umka.en.txt"))}
    assert "i'm" in en and "dasha's" in en   # apostrophes kept for the singer


# ---------------------------------------------------------------- stress overrides
REPL = {"a": "ru/A", "aa": "ru/a", "ay": "ru/a", "ee": "ru/e", "i": "ru/E", "ii": "ru/i", "ja": "ru/a",
        "je": "ru/e", "jo": "ru/o", "ju": "ru/u", "oo": "ru/o", "u": "ru/u", "uu": "ru/u", "y": "ru/Y",
        "yy": "ru/y", "d": "ru/d", "sh": "ru/sh", "pp": "ru/pj", "n": "ru/n", "s": "ru/s", "t": "ru/t"}


@pytest.mark.parametrize("raw,syl,mark,want", [
    (["d", "a", "sh", "aa"], ["да", "ша"], 0, ["d", "aa", "sh", "ay"]),                    # Да́ша
    (["sh", "ay", "pp", "i", "n", "aa"], ["шо", "пе", "на"], 1, ["sh", "a", "pp", "je", "n", "ay"]),  # Шопе́на
    # word-initial unstressed о outside the first pretonic stays "a", as zero_ru writes оживёт (review finding 4)
    (["a", "b", "oo", "r", "ay", "n", "ay"], ["о", "бо", "ро", "на"], 2, ["a", "b", "a", "r", "oo", "n", "ay"]),
    (["s", "pp", "je", "sh", "y", "t"], ["спе", "шит"], 1, ["s", "pp", "i", "sh", "yy", "t"]),  # спеши́т
])
def test_ru_rewrite_moves_stress(raw, syl, mark, want):
    isv = [p in stress.RU_STRESSED or p in {"a", "ay", "i", "y", "u"} for p in raw]
    got = stress.ru_rewrite(raw, isv, syl, mark)
    assert got == want
    assert stress.ru_g2p_stress(got, isv) == [mark]


def test_ru_rewrite_refuses_vowel_count_mismatch():
    assert stress.ru_rewrite(["d", "aa"], [False, True], ["да", "ша"], 0) is None


def test_map_symbols_uses_voicebank_table():
    assert stress.map_symbols(["d", "aa", "sh", "ay"], REPL) == ["ru/d", "ru/a", "ru/sh", "ru/a"]
    assert stress.map_symbols(["d", "a", "sh", "aa"], REPL)[1] == "ru/A"


def test_load_replacements_and_symbols(tmp_path):
    p = tmp_path / "dsdict-ru.yaml"
    p.write_text("symbols:\n- {symbol: ru/a, type: vowel}\n- {symbol: ru/d, type: stop}\n"
                 "replacements:\n- {from: aa, to: ru/a}\n- {from: d, to: ru/d}\n", encoding="utf-8")
    assert stress.load_replacements(p) == {"aa": "ru/a", "d": "ru/d"}
    assert stress.load_symbols(p) == {"ru/a", "ru/d"}
    assert stress._is_vowel_symbol("ru/a", p) and not stress._is_vowel_symbol("ru/d", p)


def test_en_candidates():
    assert stress.en_candidate("dasha's", 2, 0) == "D AA1 SH AH0 Z"
    every = stress.en_candidate("every", 2, 0)
    assert every is not None and len(stress.arpabet_stress(every)) == 2
    assert stress.arpabet_to_symbols("D AA1 SH AH0") == ["en/d", "en/aa", "en/sh", "en/ah"]


def test_ru_lyric_file_misreads_are_the_known_ones():
    """The G2P's stress vs the '+' marks, with a recorded G2P dump (built by the vocal stage)."""
    import json
    from scripts.music_spec.lyrics import load_lyrics
    g = REPO / "exp_output/music_symbolic/ru_s5/openutau/g2p.json"
    if not g.exists():
        pytest.skip("no recorded G2P dump yet")
    rows = stress.check_lyric_file(load_lyrics(REPO / "data/song_spec/lyrics/umka.ru.txt"), json.loads(g.read_text()))
    bad = sorted({r["word"].replace("+", "").replace("-", "").lower() for r in rows if r["agrees"] is False})
    assert {"даша", "шопена", "спешит"} <= set(bad)


# ---------------------------------------------------------------- accompaniment
def test_accompaniment_rules(song):
    notes = accomp.accompaniment(song)
    r = accomp.check_rules(song, notes)
    assert r["rh_doubles_melody_pc"] == 0
    assert r["rh_clashes"] == 0
    assert r["accomp_not_below_melody"] == 0
    assert r["spans_with_correct_bass"] == r["chord_spans"]
    assert r["lowest"] >= accomp.BASS_LO


def test_left_hand_register_and_eighth_grid(song):
    for n in accomp.left_hand(song):
        assert accomp.BASS_LO <= n.pitch <= 64
        assert abs(n.onset * 2 - round(n.onset * 2)) < 1e-9      # on the eighth grid
        assert n.onset + n.dur <= song.end_q + 1e-9


def test_notes_inside_their_chord_and_bar(song):
    spans = accomp.chord_spans(song.chords, song.end_q)
    for n in accomp.left_hand(song):
        s, e, c = next(x for x in spans if x[0] - 1e-9 <= n.onset < x[1] - 1e-9)
        assert n.pitch % 12 in c.pcs or n.pitch % 12 == c.bass
        assert n.onset + n.dur <= e + 1e-9


def test_bass_takes_slash_inversion():
    c = parse_chord(0.0, "F/A")
    assert accomp.bass_pitch(c, None) % 12 == 9


def test_voicing_respects_extensions_and_limit():
    c = parse_chord(0.0, "Cmaj9")
    v = accomp.voicing(c, 36, 57, None)
    pcs = {p % 12 for p in v}
    assert {4, 11} <= pcs and max(v) <= 57 and min(v) >= 43 and len(v) >= 3
    assert accomp.tone_priority(parse_chord(0.0, "G13sus4"))[:2] == [5, 10]  # suspension first, then the 7th
    assert accomp.tone_priority(parse_chord(0.0, "Dsus2"))[0] == 2
    assert accomp.tone_priority(parse_chord(0.0, "Cmaj7"))[:2] == [4, 11]


def test_voice_leading_prefers_small_moves():
    a = accomp.voicing(parse_chord(0, "Dm7"), 38, 57, None)
    b = accomp.voicing(parse_chord(0, "G7"), 43, 57, a)
    fresh = accomp.voicing(parse_chord(0, "G7"), 43, 57, None)
    move = lambda v: sum(abs(x - y) for x, y in zip(sorted(a), sorted(v)))
    assert move(b) <= move(fresh) and move(b) <= 10


def test_rh_placement_never_doubles_or_clashes():
    notes = accomp._place([4, 11, 7], 55, 70, [72, 67], 2)
    assert all(p % 12 not in {0, 7} for p in notes)
    assert not any(accomp.clashes(p, [72, 67]) for p in notes)


def test_wave_pattern():
    assert accomp.wave([1, 2, 3, 4], 7) == [1, 2, 3, 4, 3, 2, 1]
    assert accomp.wave([1, 2, 3], 4) == [1, 2, 3, 2]


# ---------------------------------------------------------------- tempo
def test_rescale_keeps_duration_and_shape():
    raw = [(0.0, 120.0), (2.0, 140.0), (4.0, 100.0)]
    out, factor = tempo.rescale(raw, 8.0, 60.0)
    f = tempo.q_to_sec_fn(out)
    assert abs(f(8.0) - 8.0) < 1e-9
    assert np.allclose([b / raw[i][1] for i, (_, b) in enumerate(out)], factor)


def test_beat_tempi_duration_preserving():
    raw = [(0.0, 60.0), (0.5, 120.0), (1.0, 60.0)]
    bt = tempo.beat_tempi(raw, 2.0)
    assert np.allclose(bt, [80.0, 60.0])


def test_smoothing_reduces_jitter_and_keeps_constant():
    x = np.array([60, 70] * 10, float)
    s = tempo.smooth_log(x)
    assert np.max(np.abs(np.diff(np.log(s)))) < np.max(np.abs(np.diff(np.log(x)))) / 3
    assert np.allclose(tempo.smooth_log(np.full(10, 66.0)), 66.0)


def test_phrase_envelope_ritardandi():
    env = tempo.phrase_envelope(16, [8.0], 16.0, 12.0)
    assert env[7] < env[6] < 1.0 and env[5] == 1.0 and env[8] == 1.0
    assert abs(env[7] - (1 - tempo.LINE_RIT)) < 1e-9
    assert env[15] < env[13] < 1.0 and env[11] == 1.0


def test_shape_keeps_spec_duration_before_final_rit():
    rng = np.random.default_rng(0)
    raw = [(q * 0.5, float(120 * np.exp(rng.normal(0, 0.1)))) for q in range(64)]
    out = tempo.shape(raw, 32.0, 66.0, [8.0, 16.0, 24.0], 24.0)
    f = tempo.q_to_sec_fn(out)
    assert abs(f(24.0) - 24.0 * 60 / 66) < 1e-6
    m = tempo.metrics(out, 32.0, 66.0, [8.0, 16.0, 24.0])
    assert m["neighbour_jitter_pct_median"] < 3.0
    assert m["line_end_tempo_vs_median_pct"] < 0
    assert f(32.0) > 32.0 * 60 / 66        # the final ritardando adds time


# ---------------------------------------------------------------- mix + qc
def test_balance_gain_math():
    from scripts.music_symbolic.mixmath import balance_gain_db, db_to_gain
    assert balance_gain_db(-20.0, -14.0, 6.0) == -12.0     # piano 6 LU louder -> 12 dB down for +6 LU vocal
    assert balance_gain_db(-20.0, -26.0, 6.0) == 0.0
    assert abs(db_to_gain(-6.0) - 0.5012) < 1e-3


def test_wer_and_normalisation():
    from scripts.music_symbolic.qc import cer, normalise, wer
    assert normalise("Ёлку, «Я жив»!", "ru") == ["елку", "я", "жив"]
    assert normalise("I'm a-live", "en") == ["im", "a", "live"]
    assert wer(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(1 / 3)
    assert wer(["a", "b"], []) == 1.0
    assert cer(["ab"], ["ab"]) == 0.0


def test_master_to_target_limits_to_the_ceiling_without_overshoot():
    """Review finding 1: pedalboard's Limiter adds makeup gain; the master must land near the ceiling, not 3 dB under."""
    pytest.importorskip("pedalboard")
    pytest.importorskip("pyloudnorm")
    pytest.importorskip("scipy")
    from scripts.music_symbolic import stages_audio
    sr = stages_audio.SR
    rng = np.random.default_rng(0)
    t = np.arange(sr * 8) / sr
    bed = 0.05 * np.sin(2 * np.pi * 220 * t) * (1 + 0.2 * rng.standard_normal(t.size))
    spikes = np.zeros_like(t)
    spikes[::sr // 2] = 0.6  # peaks a little above what -14 LUFS allows
    x = np.stack([bed + np.convolve(spikes, np.exp(-np.arange(400) / 60), "same")] * 2).astype(np.float32)
    out, log = stages_audio.master_to_target(x, -14.0, -1.0)
    assert abs(log["lufs"] + 14.0) <= 0.2
    assert log["true_peak_dbtp"] <= -1.05
    if log["true_peak_before_limiter_dbtp"] > -1.1:
        assert log["true_peak_dbtp"] >= -2.6, log  # limited to the ceiling, not far below it
