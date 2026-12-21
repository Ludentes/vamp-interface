"""Review probe: a pushed stressed syllable whose first note ends BEFORE the beat (a melisma note takes the beat)
is still judged against the next chord, though its pitch never sounds under that chord.

Line 1 'The l+ight is l+ow,' rhythm "~2 1 0.5 _2.5 2 | 6 ~2": 'light' at eighth 3 for a sixteenth (E4), then a
melisma note A4 from 3.5 over beat 3 (eighth 4), the next syllable at 6 -> felt_position puts 'light' on 4.
Chords "C F | G": E4 sounds only under C (a chord tone of C). The validator judges it against F, where it is a
non-chord tone entered and left by leap -> a violation that no listener hears. Same in score_spec.harmony_scores.
Expected (fails now): no violation for note 2; the chord-tone fit with pushes is not lower than without.
"""
import contextlib
import dataclasses
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged, styles  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402


@contextlib.contextmanager
def es_like(name="probe_push"):
    st = dataclasses.replace(styles.ELECTRO_SWING, name=name, meters=styles.COMMON_PRACTICE.meters,
                             bpm_range=(50, 140), section_bars_multiple=1, role_needs_quality=False,
                             cadences=styles.COMMON_PRACTICE.cadences)
    styles.STYLES[name] = st
    try:
        yield st
    finally:
        del styles.STYLES[name]


def artifacts(tmp_path, style):
    lyr = tmp_path / "two.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "B"}]},
         "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "G4 A4 | D4"}, {"notes": "D4 | C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 1 0.5 _2.5 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
         "surface": {"lines": [{"pitches": "G4 E4 A4 G4 D4"}, {"pitches": "D4 B3 D4 C4"}]}, "style": style}
    return staged.facts(lyr), a


def test_common_practice_accepts_the_line(tmp_path):
    L, a = artifacts(tmp_path, "common_practice")
    assert not any("note 2" in x for x in staged.validate_surface(L, a)), staged.validate_surface(L, a)


def test_push_style_should_not_judge_a_note_against_a_chord_it_never_sounds_under(tmp_path):
    with es_like():
        L, a = artifacts(tmp_path, "probe_push")
        v = staged.validate_surface(L, a)
        assert not any("note 2" in x for x in v), v   # FAILS: note 2 (E4) judged against F


def test_harmony_scores_same(tmp_path):
    lyr = tmp_path / "s.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow.\n", encoding="utf-8")
    # 'light' at q1.5 for a 32nd... use q1.5 E4 0.25 then melisma A4 from q1.75 over beat 3 (q2), where F starts
    body = "chords: C F | C\nthe:G4:3 light:E4:0.5 _:A4:2.5 is:G4:2 low:C4:8"
    lead = f"meter: 4/4\nkey: C\nbpm: 80\nlyrics: {lyr}\n% verse\n{body}\n"
    abc, side = build(lead)
    s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    cp = score_spec.harmony_scores(s)["chord_tone_fit"]
    with es_like():
        s.style = "probe_push"
        assert s.felt_onsets(), "light should count as pushed"
        es = score_spec.harmony_scores(s)["chord_tone_fit"]
    assert es >= cp, (cp, es)   # FAILS: E4 (a tone of C, sounding only under C) is scored against F
