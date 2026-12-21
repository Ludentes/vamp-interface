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

from scripts.music_spec import meter, score_spec, staged, styles  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402

ES = styles.ELECTRO_SWING


@contextlib.contextmanager
def es_like(name="review_push", **extra):
    """electro_swing's pitch and push rules with common practice's plan limits and cadences, so short two-line
    test songs pass the earlier stages."""
    st = dataclasses.replace(ES, name=name, meters=styles.COMMON_PRACTICE.meters, bpm_range=(50, 140),
                             section_bars_multiple=1, dominant_needs_seventh=False,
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
        assert any("note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord" in x for x in v), v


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
    args = ("4/4", 1, ES.syncopation.max_equal_run, ES.stress_on_beat, ES.syncopation.max_short_share, ES.syncopation.push_offsets)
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


# ---- Low: phrase_check reads a pushed line ending's function where its weight comes from -------------------

def test_phrase_check_reads_the_final_function_at_the_felt_position(tmp_path):
    """Line 1 ends 'low' at eighth 7 over G7; a rest runs over the barline, where C arrives. Pushed: weighed as the
    downbeat (1.0), so its function is read there too (T), not at the onset (D)."""
    from scripts.music_spec import phrase_check
    lyric = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"
    body = ("chords: C G7 | C | C\n~:1 the:E4:1 light:G4:2 is:F4:3 low:D4:1\n"
            "~:2 the:E4:2 night:G4:2 is:E4:2 long:C4:8")
    s = spec_from_lead(tmp_path, body, lyric=lyric)
    last = phrase_check.from_spec(s, "c").phrases[0].notes[-1]
    assert (last.weight, last.func) == (0.25, "D")   # common practice: unchanged
    with es_like():
        s.style = "review_push"
        assert s.felt_onsets()
        last = phrase_check.from_spec(s, "p").phrases[0].notes[-1]
        assert (last.weight, last.func) == (1.0, "T"), last


# ---- Low: an unknown style in every validator --------------------------------------------------------------

def test_unknown_style_in_later_validators_is_a_plain_language_error(tmp_path):
    """validate_plan reports an unknown style as a violation; the later validators used to raise KeyError from
    style_of. Now they raise ValueError with the same text (the known names), like attach_sidecar."""
    L, a = melisma_artifacts(tmp_path, "electro-swing")
    known = sorted(staged.STYLES)   # the style slice (Task 31) added blues, jazz_standard and modal_soul_jazz
    assert "common_practice" in known and "electro_swing" in known
    assert staged.validate_plan(L, a) == [f"unknown style 'electro-swing'; known: {known}"]
    for stage in ("harmony", "skeleton", "rhythm", "surface"):
        with pytest.raises(ValueError, match=r"unknown style 'electro-swing'; known: \['blues', 'common_practice'"):
            staged.VALIDATORS[stage](L, a)
    with pytest.raises(ValueError, match="unknown style"):
        staged.assemble(L, a, "x.txt")


# ---- Low: the align CLI keeps and applies the draft's style ------------------------------------------------

DRAFT = REPO / "data/song_spec/drafts/staged/en_S2.abc"


def copy_draft(tmp_path, style=None, lead_style=None):
    import json
    abc = tmp_path / "d.abc"
    abc.write_text(DRAFT.read_text(encoding="utf-8"), encoding="utf-8")
    side = json.loads(DRAFT.with_suffix(".lyrics.json").read_text(encoding="utf-8"))
    side.pop("style", None)
    if style:
        side["style"] = style
    abc.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    if lead_style:
        abc.with_suffix(".lead").write_text(f"meter: 4/4\nstyle: {lead_style}\n", encoding="utf-8")
    return abc, REPO / side["lyrics"]


def run_align(monkeypatch, argv):
    import json
    from scripts.music_spec import align as align_mod
    seen = []
    real = align_mod.align
    monkeypatch.setattr(align_mod, "align", lambda spec, lyr, style=None: seen.append(style) or real(spec, lyr, style))
    align_mod.main([str(x) for x in argv])
    return seen, json.loads(Path(argv[0]).with_suffix(".lyrics.json").read_text(encoding="utf-8"))


def test_align_cli_keeps_the_sidecars_style(tmp_path, monkeypatch):
    abc, lyr = copy_draft(tmp_path, style="electro_swing")
    seen, after = run_align(monkeypatch, [abc, lyr])
    assert seen == ["electro_swing"] and after.get("style") == "electro_swing", (seen, after.keys())


def test_align_cli_reads_the_lead_sheets_style_and_takes_style_option(tmp_path, monkeypatch):
    abc, lyr = copy_draft(tmp_path, lead_style="electro_swing")
    seen, after = run_align(monkeypatch, [abc, lyr])
    assert seen == ["electro_swing"] and after["style"] == "electro_swing"
    seen, after = run_align(monkeypatch, [abc, lyr, "--style", "common_practice"])
    assert seen == ["common_practice"] and after["style"] == "common_practice"
    with pytest.raises(ValueError, match="unknown style"):
        run_align(monkeypatch, [abc, lyr, "--style", "electro-swing"])


def test_align_cli_on_a_plain_draft_writes_no_style(tmp_path, monkeypatch):
    """No sidecar style, no lead sheet: common practice, and the sidecar keeps its old shape (no style key)."""
    abc, lyr = copy_draft(tmp_path)
    seen, after = run_align(monkeypatch, [abc, lyr])
    assert seen == ["common_practice"] and "style" not in after


# ---- Low: the staged brief's song description follows the style --------------------------------------------

def test_electro_brief_does_not_describe_a_nocturne():
    from scripts.music_spec import staged_run
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    p = staged_run.prompt("plan", lines, {"style": "electro_swing"}, "en", "", None)
    assert "Electro-swing" in p
    assert "nocturne" not in p.lower() and "solo piano" not in p.lower()
    assert "electro-swing" in staged_run.song_for("electro_swing").lower()


def test_common_practice_brief_keeps_the_nocturne_description():
    from scripts.music_spec import staged_run
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    p = staged_run.prompt("plan", lines, {}, "en", "", None)
    assert f"The song: {staged_run.SONG} Language" in p
    assert staged_run.song_for("common_practice") == staged_run.SONG
    assert staged_run.prompt("plan", lines, {}, "en", "", None, song="Custom.").count("The song: Custom.") == 1


# ---- design gap: score_spec applies the style's own yardsticks ----------------------------------------------
# Lead-sheet durations are eighths; Spec times are quarters.

def test_score_spec_gate_enforces_the_push_cap(tmp_path):
    """'light' at q1.5 held over beat 3 and 'low' at q3.5 held over the barline: 2 of 2 stressed syllables pushed,
    over electro_swing's 30 %. Common practice has no push gate at all (its gate keys are unchanged)."""
    pushed = "chords: C | C\nthe:E4:3 light:G4:3 is:E4:1 low:C4:9"
    s = spec_from_lead(tmp_path, pushed)
    assert "G6_pushes" not in score_spec.gates(s)
    s.style = "electro_swing"
    assert len(s.felt_onsets()) == 2
    g = score_spec.gates(s)["G6_pushes"]
    assert g == "2 of 2 stressed syllables pushed (100 %); the electro_swing style allows at most 30 %", g
    assert not score_spec.score(s)["pass"]
    straight = spec_from_lead(tmp_path, "chords: C | C\nthe:E4:2 light:G4:2 is:E4:2 low:C4:10", style="electro_swing")
    assert score_spec.gates(straight)["G6_pushes"] is None


def test_chord_tone_fit_counts_the_styles_extensions_and_blue_notes(tmp_path):
    body = "chords: C | C\nthe:E4:2 light:{p}:2 is:E4:2 low:C4:10"
    for pitch in ("D4", "Eb4"):   # the 9th of a major chord; the blue third over the tonic
        s = spec_from_lead(tmp_path, body.format(p=pitch))
        cp = score_spec.harmony_scores(s)["chord_tone_fit"]
        s.style = "electro_swing"
        assert score_spec.harmony_scores(s)["chord_tone_fit"] > cp, pitch


def test_chord_tone_fit_blue_note_over_a_predominant_is_still_a_miss(tmp_path):
    s = spec_from_lead(tmp_path, "chords: F | C\nthe:A4:2 light:Eb4:2 is:F4:2 low:C4:10")
    cp = score_spec.harmony_scores(s)["chord_tone_fit"]
    s.style = "electro_swing"
    assert score_spec.harmony_scores(s)["chord_tone_fit"] == cp


@pytest.mark.parametrize("approach,cp,es", [
    ("Db7", 0.7, 1.0),   # bII7, the tritone substitute
    ("Bb7", 0.7, 1.0),   # bVII7, the backdoor dominant
    ("Db", 0.7, 0.7),    # a bII triad is no dominant
    ("G7", 1.0, 1.0),    # V7 as before
])
def test_cadence_score_accepts_the_styles_dominant_approaches(tmp_path, approach, cp, es):
    s = spec_from_lead(tmp_path, f"chords: C | {approach} | C\nthe:E4:2 light:G4:2 is:E4:4 low:C4:16")
    assert score_spec.harmony_scores(s)["cadence"] == pytest.approx(cp)
    s.style = "electro_swing"
    assert score_spec.harmony_scores(s)["cadence"] == pytest.approx(es)


# ---- nits: the tonic's mode at a closing cadence; ø7 extensions --------------------------------------------

def es_harmony(tmp_path, key, lines):
    sys.path.insert(0, str(Path(__file__).parent))
    import test_push_rule as T
    L, a = T.four_lines(tmp_path, [T.STRAIGHT] * 4, style="electro_swing", bpm=122)
    a["plan"]["key"] = key
    a["plan"]["lines"] = [{"bars": 2, "group": g} for g in "ABAC"]
    a["harmony"] = {"lines": [{"chords": c, "cadence": cad} for c, cad in lines]}
    return L, a


MAJOR = [("C Am7 | Dm7 G7", "HC"), ("C | G7 Am7", "DC"), ("C Am7 | Dm7 G7", "HC")]
MINOR = [("Cm Abmaj7 | Dm7b5 G7", "HC"), ("Cm | G7 Ab", "DC"), ("Cm Abmaj7 | Dm7b5 G7", "HC")]


@pytest.mark.parametrize("final", ["Cm7", "Cm", "Cm6"])
def test_a_minor_tonic_does_not_close_a_major_key(tmp_path, final):
    L, a = es_harmony(tmp_path, "C", MAJOR + [(f"C | G7 {final}", "PAC")])
    assert any("line 4: a PAC needs" in x for x in staged.validate_harmony(L, a)), staged.validate_harmony(L, a)


@pytest.mark.parametrize("final", ["Cm7", "Cm", "Cm6"])
def test_minor_tonics_close_a_minor_key(tmp_path, final):
    L, a = es_harmony(tmp_path, "Cm", MINOR + [(f"Cm | G7 {final}", "PAC")])
    assert staged.validate_harmony(L, a) == []


def test_half_diminished_extensions_from_the_research_table():
    """docs/research/sources/2026-12-21-jazz-style/report.md, chord tones by quality: ø7 +11, b13."""
    from test_styles import tones                          # Task 13: harmony.note_role, not Style.chord_tones
    assert {7, 10} <= tones(ES, "Dm7b5")                   # D F Ab C, + G (11) and Bb (b13)
    assert tones(styles.COMMON_PRACTICE, "Dm7b5") == frozenset({2, 5, 8, 0})


# ---- missing test: a push on the song's final syllable -------------------------------------------------------
# Decision: the song's final syllable is never pushed onto a beat at or after the song's end (no beat follows the
# song, so nothing is held over it). staged used to weigh it as a downbeat (pos % bar) and Spec as a beat (0.5);
# both now leave it where it is sung, as rhythm_feasible already did for a line's last syllable.

def test_song_final_syllable_is_not_pushed_past_the_end_in_staged(tmp_path):
    from test_push_rule import four_lines, STRAIGHT
    with es_like():
        L, a = four_lines(tmp_path, [STRAIGHT, STRAIGHT, STRAIGHT, "~2 2 3 2 ~6 1"], style="review_push")
        v = staged.validate_rhythm(L, a)   # 'strong' at eighth 15, the song's last eighth
        assert "line 4: stressed syllables between beats (strong); stresses go on beats" in v, v


def test_song_final_syllable_is_not_pushed_past_the_end_in_spec(tmp_path):
    s = spec_from_lead(tmp_path, "chords: C\nthe:E4:2 light:G4:2 is:E4:3 low:C4:1", style="electro_swing")
    assert s.felt_onsets() == {}
    # the same syllable with a bar after it is pushed onto that downbeat
    s = spec_from_lead(tmp_path, "chords: C | C\nthe:E4:2 light:G4:2 is:E4:3 low:C4:9", style="electro_swing")
    assert list(s.felt_onsets().values()) == [4.0]


def test_song_final_push_inside_the_last_bar_still_counts(tmp_path):
    """'low' at q1.5 held to the end: pushed onto beat 3 (q2), inside the song, in staged and Spec alike."""
    s = spec_from_lead(tmp_path, "chords: C\nthe:E4:1 light:G4:1 is:E4:1 low:C4:5", style="electro_swing")
    assert list(s.felt_onsets().values()) == [2.0]
    assert meter.felt_position(1.5, 4.0, "4/4", ES) == 2.0      # quarters
