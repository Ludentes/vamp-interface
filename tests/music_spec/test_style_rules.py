"""The validators read the new style fields (composer-fundamentals plan, Task 29): modes, allowed chord kinds,
harmonic rhythm, the open-line rule, voice leading (parallels, non-chord types) and chord scales; common practice's
messages stay as they were.
"""
import contextlib
import copy
import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged, styles  # noqa: E402
from scripts.music_spec.harmony import analyse, note_role, parse_key  # noqa: E402
from scripts.music_spec.styles import HarmonicRhythm, VoiceLeading  # noqa: E402


@contextlib.contextmanager
def custom_style(base=styles.COMMON_PRACTICE, **fields):
    st = dataclasses.replace(base, name="test_rules", **fields)
    styles.STYLES[st.name] = st
    try:
        yield st
    finally:
        del styles.STYLES[st.name]


def period(tmp_path):
    """test_styles.period: a two-line period that passes every stage under common practice."""
    lyr = tmp_path / "period.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
         "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]},
         "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "E4 F4 E4 D4 C4"}]}}
    return staged.facts(lyr), a


def all_messages(L, a):
    return [m for f in staged.VALIDATORS.values() for m in f(L, a)]


def test_period_still_passes_under_common_practice(tmp_path):
    L, a = period(tmp_path)
    assert all_messages(L, a) == []


def test_modes_reach_the_plan(tmp_path):
    L, a = period(tmp_path)
    with custom_style(modes=frozenset({"dorian"})):
        a["style"] = "test_rules"
        a["plan"]["key"] = "F dorian"
        assert staged.validate_plan(L, a) == []
        a["plan"]["key"] = "Eb"
        assert any("mode major is not among the test_rules style's modes ['dorian']" in v
                   for v in staged.validate_plan(L, a))
    a = period(tmp_path)[1]
    a["plan"]["key"] = "D dorian"      # common practice: major and minor only (spec *Style as data*)
    assert any("mode dorian is not among" in v and "['major', 'minor']" in v for v in staged.validate_plan(L, a))


def test_modes_reach_a_section_key(tmp_path):
    L, a = period(tmp_path)
    a["plan"]["lines"][1]["key"] = "D mixolydian"
    assert any("line 2: key 'D mixolydian': mode mixolydian is not among" in v for v in staged.validate_plan(L, a))


def test_harmonic_rhythm_per_bar(tmp_path):
    L, a = period(tmp_path)
    a["harmony"]["lines"][0]["chords"] = "C Dm Em F | G"
    a["harmony"]["lines"][1]["chords"] = "C Dm Em F | G C"
    assert "line 1: one or two chords per bar" in staged.validate_harmony(L, a)
    with custom_style(harmonic_rhythm=HarmonicRhythm(per_bar=(1, 4))):
        a["style"] = "test_rules"
        assert staged.validate_harmony(L, a) == []
        a["harmony"]["lines"][0]["chords"] = "C Dm F | G"       # three chords split 4/4 off its beats
        a["harmony"]["lines"][1]["chords"] = "C Dm F | G C"
        assert any("line 1: chords change on beats" in v for v in staged.validate_harmony(L, a))
    with custom_style(harmonic_rhythm=HarmonicRhythm(per_bar=(1, 4), on_beats_only=False)):
        a["style"] = "test_rules"
        assert staged.validate_harmony(L, a) == []


def test_held_bar(tmp_path):
    """per_bar (0, 2): a bar may hold the previous chord (written empty)."""
    L, a = period(tmp_path)
    a["harmony"]["lines"][0]["chords"] = "C F |"
    a["harmony"]["lines"][1]["chords"] = "C F | G C"
    assert "line 1: one or two chords per bar" in staged.validate_harmony(L, a)
    with custom_style(harmonic_rhythm=HarmonicRhythm(per_bar=(0, 2)), open_line_required=False):
        a["style"] = "test_rules"
        assert not any("chords per bar" in v for v in staged.validate_harmony(L, a))
        a["harmony"]["lines"][0]["chords"] = "| C F"
        assert any("line 1: the first bar of a line names its chord" in v for v in staged.validate_harmony(L, a))


def test_allowed_kinds_names_a_chord(tmp_path):
    L, a = period(tmp_path)
    a["harmony"]["lines"][1]["chords"] = "C F | Db7 C"          # subV7 then I
    with custom_style(base=styles.ELECTRO_SWING, allowed_kinds=frozenset(styles.KINDS) - {"tritone_sub"},
                      chord_menu=styles.ELECTRO_SWING.chord_menu[:1]):
        a["style"] = "test_rules"
        assert "line 2: Db7 (subV7, tritone_sub) is not among the test_rules style's chord kinds" \
            in staged.validate_harmony(L, a)


def test_electro_default_kinds_name_nothing():
    """Electro keeps every kind: its committed acceptance artifacts get no chord-kind message (F7)."""
    from scripts.music_spec.style_regression import lyrics_for
    arts = sorted((REPO / "exp_output/electro_swing/acceptance/staged").glob("*/artifacts.json"))
    assert arts
    for art in arts:
        a = json.loads(art.read_text(encoding="utf-8"))
        assert a.get("style") == "electro_swing"
        L = staged.facts(lyrics_for(art))
        assert not any("chord kinds" in v for v in staged.validate_harmony(L, a)), art


def test_open_line_required(tmp_path):
    L, a = period(tmp_path)
    a["harmony"]["lines"][0]["cadence"] = "PAC"
    a["harmony"]["lines"][0]["chords"] = "C F | G C"
    a["harmony"]["lines"][1]["chords"] = "C F | G C"
    a["plan"]["lines"][1]["group"] = "A"
    msg = [v for v in staged.validate_harmony(L, a) if "no line ends open" in v]
    assert msg == ["no line ends open (DC or HC): without a question there is no answer, every line sounds final"]
    with custom_style(open_line_required=False):
        a["style"] = "test_rules"
        assert not any("no line ends open" in v for v in staged.validate_harmony(L, a))


def parallel_fifths(tmp_path):
    """Line 1 sings C5 over F (bass F3) then D5 over G (bass G3): parallel fifths at chord 3."""
    L, a = period(tmp_path)
    a["surface"]["lines"][0]["pitches"] = "E4 C5 C5 D5"
    return L, a


def test_parallels_report_by_default(tmp_path):
    L, a = parallel_fifths(tmp_path)
    assert not any("parallel" in v for v in staged.validate_surface(L, a))


def test_parallels_forbid(tmp_path):
    L, a = parallel_fifths(tmp_path)
    with custom_style(voice_leading=VoiceLeading(parallels="forbid")):
        a["style"] = "test_rules"
        assert "line 1: parallel fifths/octaves between melody and bass at chord 3" in staged.validate_surface(L, a)
        L2, b = period(tmp_path)
        b["style"] = "test_rules"
        assert not any("parallel" in v for v in staged.validate_surface(L2, b))


def test_nonchord_types_from_the_style(tmp_path):
    """Line 1's third note, E4 over F between F4 and D4, is a passing tone: allowed by default, named by a style
    that allows no non-chord types."""
    L, a = period(tmp_path)
    assert staged.validate_surface(L, a) == []
    with custom_style(voice_leading=VoiceLeading(nonchord_types=frozenset({"neighbour"}))):
        a["style"] = "test_rules"
        assert "line 1, note 3: a passing non-chord tone is not among the test_rules style's non-chord types " \
               "(neighbour)" in staged.validate_surface(L, a)


def test_chord_scales_make_tensions_stable():
    k = parse_key("C")
    with custom_style(chord_scales=True) as st:
        r = analyse(["Dm7"], k, st).readings[0]
        assert note_role(64, r, k, st) == "extension"                     # E, the ninth of Dm7 (Dorian)
    r = analyse(["Dm7"], k, styles.COMMON_PRACTICE).readings[0]
    assert note_role(64, r, k, styles.COMMON_PRACTICE) == "scale"


def test_common_practice_messages_unchanged(tmp_path):
    L, a = period(tmp_path)
    b = copy.deepcopy(a)
    b["harmony"]["lines"][0]["chords"] = "C F G | G"
    assert staged.validate_harmony(L, b) == ["line 1: one or two chords per bar"]


# ---- the score reads the style's harmonic-rhythm band and sixteenth density -------------------------------------

def styled_lead(tmp_path, style, line1="the:E4:2 light:G4:2 is:C5:4 low:B4:8",
                line2="the:A4:2 night:F4:2 is:D4:4 slow:C4:8"):
    from scripts.music_spec import compose
    from scripts.music_spec.spec import load_draft
    lyr = tmp_path / "t.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n", encoding="utf-8")
    text = (f"meter: 4/4\nkey: C\nbpm: 80\nlyrics: {lyr}\nstyle: {style}\n% verse\nchords: C | G7 | F | C\n"
            f"{line1}\n{line2}\n")
    abc, side = compose.build(text)
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


def test_score_harmonic_rhythm_band_from_the_style(tmp_path):
    from scripts.music_spec.score_spec import harmony_scores
    assert harmony_scores(styled_lead(tmp_path, "common_practice"))["harmonic_rhythm"] == 1.0
    with custom_style(harmonic_rhythm=HarmonicRhythm(band=(3.0, 4.0))):
        assert harmony_scores(styled_lead(tmp_path, "test_rules"))["harmonic_rhythm"] == 0.0


def test_sixteenth_density_reported_only_when_named(tmp_path):
    from scripts.music_spec.score_spec import HELD_OUT, rhythm_scores, sixteenth_share
    assert "sixteenth_density" not in rhythm_scores(styled_lead(tmp_path, "common_practice"))
    with custom_style(syncopation=styles.SyncopationRules(sixteenth_density=(0.1, 0.4))):
        spec = styled_lead(tmp_path, "test_rules", line1="the:E4:1.5 light:G4:2.5 is:C5:4 low:B4:8")
        assert sixteenth_share(spec) == pytest.approx(1 / 8)      # "light" starts on the a of beat 1
        assert rhythm_scores(spec)["sixteenth_density"] == 1.0 and "sixteenth_density" in HELD_OUT
