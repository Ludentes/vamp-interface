"""Final whole-branch review fixes (composer fundamentals, final-review.md I1-I4, M2): the intro quote when a draft
ends in rests, the outro from style data, written triplets under swing and shuffle, and the anticipations on the
vocal's phrases. CPU only, no audio renders.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_final_review_fixes.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests/music_symbolic"))

import test_patterns as tp  # noqa: E402

from scripts.music_symbolic import patterns  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

# a line sung in its first two bars, resting in bars 3-4 (blues call and response): the draft ends in two bars of rest
SING_FIRST = "{w0}:{p0}:2 {w1}:{p1}:2 {w2}:{p2}:4 {w3}:{p3}:8 ~:16"


def _draft(tmp_path, name, line=SING_FIRST):
    old = tp.LINE
    tp.LINE = line
    try:
        return tp.lead(tmp_path, name, **tp.FIXTURES[name])
    finally:
        tp.LINE = old


# ---------------------------------------------------------------- I1: intro quote
@pytest.mark.parametrize("name", ["blues", "dorian"])
def test_intro_quotes_the_last_bars_that_have_notes(tmp_path, name):
    spec = _draft(tmp_path, name)
    draft_end = spec.bars[-1][0] + spec.bars[-1][1]
    assert spec.notes[-1].onset + spec.notes[-1].dur <= draft_end - 2 * spec.bars[0][1] + 1e-9   # trailing rests
    song = build_song(spec)                                           # crashed with max() of an empty list
    blen = spec.bars[0][1]
    assert song.intro_q == 2 * blen
    intro = [n for n in song.rh_melody if n[0] < song.intro_q - 1e-9]
    assert intro and all(t + d <= song.intro_q + 1e-9 for t, _, d in intro)       # no quote runs into the voice
    # the quoted bars are the last line's sung bars (draft bars 3-4 from the end), its pitches up an octave or not
    last = [n for n in spec.notes if n.onset >= draft_end - 4 * blen - 1e-9]
    shift = {p - (n.pitch + song.transpose) for (_, p, _), n in zip(intro, last)}
    assert len(shift) == 1 and shift.pop() in (0, 12)
    assert "bars" in song.form["intro"] and "quoted" in song.form["intro"]


SING_THROUGH = "{w0}:{p0}:4 {w1}:{p1}:4 {w2}:{p2}:8 {w3}:{p3}:16"   # sung from the first beat to the end


def test_intro_unchanged_when_the_last_bars_are_sung(tmp_path):
    song = build_song(_draft(tmp_path, "blues", SING_THROUGH))
    assert song.form["intro"].startswith("2 bars added: the last 2 bars of the draft quoted by the piano")


# ---------------------------------------------------------------- M2: hypermeter from the draft's first bar
def test_strong_bars_start_the_vocal_phrases(tmp_path):
    """The fixtures' lines are four bars, the voice entering on their third bar; build_song adds two intro bars.
    The hypermetric downbeats (weight 1) are the lines' first bars, counted from the draft, not from the intro."""
    song = build_song(tp.lead(tmp_path, "dorian", **tp.FIXTURES["dorian"]))
    blen = song.spec.bars[0][1]
    ctxs = patterns.contexts(song, "soul_jazz_riff", "comp")
    strong = {round(c.bar_q, 6) for c in ctxs if c.hyper == 1.0}
    phrase_starts = {round(a - 2 * blen, 6) for a, _ in song.line_spans}
    assert phrase_starts and phrase_starts <= strong
    assert all(round(c.bar_q - song.intro_q, 6) % (4 * blen) == 0 for c in ctxs if c.hyper == 1.0 and c.bar_q >= song.intro_q)


# ---------------------------------------------------------------- I2: the outro from style data
@pytest.mark.parametrize("name,want", [("blues", ("7", "7", 5)), ("two_five", ("maj7", "maj7", 5)),
                                       ("dorian", ("m7", "m7", 0))])
def test_outro_chords_come_from_the_style(tmp_path, name, want):
    """A line sung to the end gets the two outro bars: blues IV7 - I7, jazz IVmaj7 - Imaj7, the Dorian i7 held;
    never a plain triad."""
    from scripts.music_spec.harmony import name_pc
    song = build_song(_draft(tmp_path, name, SING_THROUGH))
    assert song.outro_q > 0
    tail = [c for c in song.chords if c.time >= song.end_q - song.outro_q - 1e-9]
    assert len(tail) == 2
    key = song.spec.key_at(song.end_q - 1e-6)
    q1, q2, step = want
    assert tail[0].symbol.endswith(q1) and tail[1].symbol.endswith(q2)
    assert (tail[0].root - name_pc(key.tonic)) % 12 == step and tail[1].root == name_pc(key.tonic)
    assert all(len(c.pcs) >= 4 for c in tail)                                  # sevenths, no triad


def test_common_practice_outro_unchanged(tmp_path):
    """No outro field: IV - I as before (the nocturne and electro builds are pinned by their own guards)."""
    from scripts.music_spec.styles import STYLES
    assert STYLES["common_practice"].outro == {} and STYLES["electro_swing"].outro == {}


def test_blues_build_has_no_boogie_clash(tmp_path):
    song = build_song(_draft(tmp_path, "blues", SING_THROUGH))
    notes = patterns.play(song, "blues_shuffle", "bass", patterns.boogie_bass)
    rules = patterns.check_rules(song, notes, [], "blues_shuffle")
    assert rules["boogie_chord_clashes"] == 0 and patterns.rules_broken(rules) == []


def test_boogie_b7_under_a_maj7_chord_is_caught(tmp_path):
    """The old outro's IVmaj7 bar: the boogie's fixed b7 a semitone under the chord's maj7 breaks the rule."""
    fx = dict(tp.FIXTURES["blues"], chords="F7 | Bbmaj7 | F7 | F7 | Bb7 | Bb7 | F7 | F7 | C7 | Bb7 | F7 | C7")
    old = tp.FIXTURES["blues"]
    tp.FIXTURES["blues"] = fx
    try:
        song = build_song(_draft(tmp_path, "blues"))
    finally:
        tp.FIXTURES["blues"] = old
    notes = patterns.play(song, "blues_shuffle", "bass", patterns.boogie_bass)
    rules = patterns.check_rules(song, notes, [], "blues_shuffle")
    assert rules["boogie_chord_clashes"] > 0 and "boogie_chord_clashes" in patterns.rules_broken(rules)


@pytest.mark.parametrize("name,line", [(n, ln) for n in ("blues", "two_five", "dorian")
                                       for ln in (SING_FIRST, SING_THROUGH)])
def test_textures_build_with_added_intro_and_outro(tmp_path, name, line):
    """The score stage (every texture rule) passes over the quoted intro and the style's outro."""
    from test_texture_build import _ctx
    from scripts.music_symbolic import build
    _draft(tmp_path, name, line)
    ctx = _ctx(tmp_path / f"{name}.abc", tmp_path / "out")
    res = build.stage_score(ctx)
    assert patterns.rules_broken(res["rules"]) == []


# ---------------------------------------------------------------- I4: QC pairs the laid-back vocal on its written onset
def test_jazz_build_passes_vocal_piano_sync(tmp_path):
    """A jazz_standard build (vocal 20 ms behind): stems synthesised as clicks exactly where the score puts each
    piano and vocal onset (the lag included); qc.sync finds the shared onsets on the written grid and the vocal
    minus piano median is the intended lag, taken off: the vocal_piano_sync check passes."""
    import shutil
    import numpy as np
    import soundfile as sf
    from test_texture_build import _ctx
    from scripts.music_symbolic import build, qc
    from scripts.music_symbolic.stages_audio import expected_piano_onsets
    _draft(tmp_path, "two_five", tp.LINE)
    ctx = _ctx(tmp_path / "two_five.abc", tmp_path / "out")
    build.stage_score(ctx)
    assert ctx.read_log("score")["accompaniment_rules"]["vocal_laid_back_ms"] == 20.0
    shutil.copy(ctx.out / "midi/piano_score.mid", ctx.out / "midi/piano.mid")
    bpm = ctx.song.spec.bpm
    f = lambda q: q * 60.0 / bpm                                                  # noqa: E731 (flat tempo)
    sung = [v for v in ctx.song.vocal if v.kind in ("word", "cont", "melisma")]
    stems = ctx.out / "final/stems"
    stems.mkdir(parents=True)
    rng = np.random.default_rng(0)
    n = int((f(ctx.song.end_q) + 1.0) * qc.SR)

    def clicks(times):
        y = np.zeros(n, dtype=np.float32)
        for t in times:
            i = int(round(t * qc.SR))
            y[i:i + 480] += (rng.standard_normal(min(480, n - i)) * np.exp(-np.arange(min(480, n - i)) / 80)).astype(np.float32)
        return y
    sf.write(stems / "two_five_piano.flac", clicks(expected_piano_onsets(ctx)), qc.SR)
    sf.write(stems / "two_five_vocal_dry.flac", clicks([f(v.onset) for v in sung]), qc.SR)
    s = qc.sync(ctx, f)
    assert s["vocal_lag_quarters"] == pytest.approx(0.02 * bpm / 60)
    assert s["shared_onsets"] > 0 and s["vocal_minus_piano_shared"]["n"] > 0
    assert abs(s["vocal_minus_piano_shared"]["median_signed_ms"]) <= qc.THRESHOLDS["vocal_minus_piano_ms_max"]
    assert abs(s["vocal_minus_piano_shared"]["median_signed_ms"]) < 10                   # the lag is taken off
