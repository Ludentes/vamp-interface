"""Regression tests from the code review of the electro-swing branch
(exp_output/electro_swing/review/findings.md; the reviewer's probes in exp_output/electro_swing/review/probes/,
adapted here). Each test failed before its fix.

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import contextlib
import dataclasses
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged, styles  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402

ES = styles.ELECTRO_SWING


@contextlib.contextmanager
def es_like(name="review_push", **extra):
    """electro_swing's pitch and push rules with common practice's plan limits and cadences, so short two-line
    test songs pass the earlier stages."""
    st = dataclasses.replace(ES, name=name, meters=styles.COMMON_PRACTICE.meters, bpm_range=(50, 140),
                             section_bars_multiple=1, role_needs_quality=False,
                             cadences=styles.COMMON_PRACTICE.cadences, **extra)
    styles.STYLES[name] = st
    try:
        yield st
    finally:
        del styles.STYLES[name]


def spec_from_lead(tmp_path, body, lyric="lang: en\n[verse]\nThe l+ight is l+ow.\n", style="common_practice",
                   bpm=80, key="C"):
    lyr = tmp_path / "s.en.txt"
    lyr.write_text(lyric, encoding="utf-8")
    abc, side = build(f"meter: 4/4\nkey: {key}\nbpm: {bpm}\nlyrics: {lyr}\n% verse\n{body}\n")
    s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    s.style = style
    return s


# ---- Medium: a pushed syllable whose first note is followed by a melisma before the beat -------------------

def melisma_artifacts(tmp_path, style):
    """'light' at eighth 3 for a sixteenth (E4), then a melisma A4 from 3.5 over beat 3 (eighth 4), where the chord
    changes C -> F; the next syllable at 6. The syllable is pushed (felt on 4), but E4 sounds only under C."""
    lyr = tmp_path / "two.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "B"}]},
         "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "G4 A4 | D4"}, {"notes": "D4 | C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 1 0.5 _2.5 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
         "surface": {"lines": [{"pitches": "G4 E4 A4 G4 D4"}, {"pitches": "D4 B3 D4 C4"}]}, "style": style}
    return staged.facts(lyr), a


def test_melisma_control_common_practice_accepts_the_line(tmp_path):
    L, a = melisma_artifacts(tmp_path, "common_practice")
    assert not any("note 2" in x for x in staged.validate_surface(L, a)), staged.validate_surface(L, a)


def test_pushed_note_followed_by_a_melisma_is_judged_at_its_onset_chord(tmp_path):
    with es_like():
        L, a = melisma_artifacts(tmp_path, "review_push")
        v = staged.validate_surface(L, a)
        assert not any("note 2" in x for x in v), v


@pytest.mark.parametrize("rhythm,pitches", [
    ("~2 1 2 _1 2 | 6 ~2", "C4 E4 A4 G4 D4"),     # E4 itself held from 3 to 5, over the change at 4
    ("~2 1 0.5 ~1.5 3 | 6 ~2", "C4 E4 A4 D4"),    # E4 3-3.5, then a rest through 4; 'is' at 5
])
def test_a_push_that_reaches_the_beat_still_takes_the_felt_chord(tmp_path, rhythm, pitches):
    """The ruling holds when the note itself, or a rest after it, reaches the beat: E4 (a tone of C) leapt into and
    out of is judged against F, the felt chord, and flagged; common practice judges it against C."""
    L, a = melisma_artifacts(tmp_path, "common_practice")
    a["rhythm"]["lines"][0]["rhythm"] = rhythm
    a["surface"]["lines"][0]["pitches"] = pitches
    a["skeleton"]["lines"][0]["notes"] = "C4 A4 | D4"
    assert not any("note 2" in x for x in staged.validate_surface(L, a)), staged.validate_surface(L, a)
    with es_like():
        a["style"] = "review_push"
        v = staged.validate_surface(L, a)
        assert any("note 2: a note outside the chord" in x for x in v), v


def test_harmony_scores_judge_a_melisma_led_push_at_its_onset(tmp_path):
    body = "chords: C F | C\nthe:G4:3 light:E4:0.5 _:A4:2.5 is:G4:2 low:C4:8"
    s = spec_from_lead(tmp_path, body)
    cp = score_spec.harmony_scores(s)["chord_tone_fit"]
    with es_like():
        s.style = "review_push"
        assert s.felt_onsets(), "light should count as pushed"
        es = score_spec.harmony_scores(s)["chord_tone_fit"]
    assert es >= cp, (cp, es)


def test_harmony_scores_still_use_the_felt_chord_for_a_held_push(tmp_path):
    """'light' D4 at q1.5 held over q2 where C -> G: pushed, D is a tone of G (the felt chord) -> better fit."""
    body = "chords: C G | C\nthe:E4:3 light:D4:2 is:E4:1 low:C4:10"
    s = spec_from_lead(tmp_path, body)
    cp = score_spec.harmony_scores(s)["chord_tone_fit"]
    with es_like():
        s.style = "review_push"
        assert score_spec.harmony_scores(s)["chord_tone_fit"] > cp


# ---- Medium: the plan stage and the song-level push cap ----------------------------------------------------

def short_lines(tmp_path, n_push_only: int, n_lines: int = 8):
    """n_push_only lines 'and a l+ong d+ay' (xx//: one bar fits only with a push), the rest 'l+ong is the d+ay'
    (/xx/: one bar fits straight)."""
    lyr = tmp_path / "short.en.txt"
    text = "".join("and a l+ong d+ay,\n" if i < n_push_only else "l+ong is the d+ay,\n" for i in range(n_lines))
    lyr.write_text("lang: en\n[verse]\n" + text, encoding="utf-8")
    return staged.facts(lyr)


def es_plan(n_lines=8):
    groups = ["A", "A'", "B", "B'", "C", "C'", "D", "D'"][:n_lines]
    return {"style": "electro_swing", "plan": {"meter": "4/4", "key": "C", "bpm": 122, "climax_line": 1,
                                               "lines": [{"bars": 1, "group": g} for g in groups]}}


def test_min_pushes_counts_the_pushes_a_line_cannot_do_without():
    pat = (False, False, True, True)
    args = ("4/4", 1, ES.max_equal_run, ES.stress_on_beat, ES.max_short_share, ES.push_offsets)
    assert staged.min_pushes(pat, *args) == 1
    assert staged.min_pushes((True, False, False, True), *args) == 0
    # nine stresses in one bar: infeasible even with pushes
    assert staged.min_pushes((True,) * 9, *args) is None


def test_plan_flags_a_song_the_push_cap_makes_impossible(tmp_path):
    """Eight xx// lines in one bar each: each needs a push, 8 of 16 stressed syllables = 50 % > 30 %. The
    plan used to pass and every rhythm then failed the cap (reviewer probe test_plan_ignores_push_cap.py)."""
    L = short_lines(tmp_path, 8)
    assert all(l.pattern == "xx//" for l in L)
    v = staged.validate_plan(L, es_plan())
    assert len(v) == 1 and "pushed" in v[0] and "30 %" in v[0] and "give those lines more bars" in v[0], v
    assert v[0].startswith("the plan needs at least 8 of 16 stressed syllables pushed (50 %)"), v


def test_plan_with_few_push_only_lines_passes_the_cap(tmp_path):
    """Two push-only lines: 2 pushes of 2*2 + 6*2 = 16 stressed syllables, 12 % -- under the cap."""
    L = short_lines(tmp_path, 2)
    assert [l.pattern for l in L[:3]] == ["xx//", "xx//", "/xx/"]
    v = staged.validate_plan(L, es_plan())
    assert not any("pushed" in x for x in v), v
