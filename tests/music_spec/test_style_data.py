"""Style as data (composer-fundamentals design, *Style as data, form and the briefs slice*; plan Task 28): every
profile loads and passes check_profile, an unknown texture is named, and the new fields' defaults reproduce today's
common-practice behaviour.
"""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import styles  # noqa: E402
from scripts.music_spec.styles import (COMMON_PRACTICE as CP, ELECTRO_SWING as ES, STYLES,  # noqa: E402
                                       HarmonicRhythm, VoiceLeading, check_profile)


def test_every_profile_loads():
    for st in STYLES.values():
        assert check_profile(st) == [], st.name


def test_unknown_texture_fails_at_check():
    problems = check_profile(replace(CP, texture="polka"))
    assert any("polka" in p for p in problems)


def test_unknown_mode_feel_cadence_and_menu_kind_fail_at_check():
    assert any("lydian_flat" in p for p in check_profile(replace(CP, modes=frozenset({"lydian_flat"}))))
    assert any("waltz" in p for p in check_profile(replace(CP, feel="waltz")))
    assert any("XC" in p for p in check_profile(replace(CP, final="XC")))
    assert any("XC" in p for p in check_profile(replace(CP, open_=frozenset({"HC", "XC"}))))
    narrow = replace(ES, allowed_kinds=frozenset({"diatonic"}))
    assert any("tritone_sub" in p for p in check_profile(narrow))
    assert any("6+1" in p for p in check_profile(replace(CP, meter_groups={"7/8": ("6+1",)})))


def test_defaults_are_todays_behaviour():
    assert CP.harmonic_rhythm == HarmonicRhythm()
    assert CP.harmonic_rhythm.per_bar == (1, 2) and CP.harmonic_rhythm.band == (0.5, 2.0)
    assert CP.voice_leading.parallels == "report"
    assert CP.voice_leading.leading_tone_rises and CP.voice_leading.sevenths_fall
    assert "unprepared" not in CP.voice_leading.nonchord_types
    assert CP.form.bars_per_line == (1, 4)
    assert CP.texture == "nocturne" and CP.feel == "straight"
    assert CP.modes == frozenset({"major", "minor"})
    assert CP.deceptive and CP.open_line_required and not CP.chord_scales
    assert CP.chord_menu == ()
    assert CP.allowed_kinds == frozenset(styles.KINDS)


def test_electro_re_expressed():
    assert ES.voice_leading == VoiceLeading(leading_tone_rises=False, sevenths_fall=True, six_four_check=False)
    assert ES.texture == "electro_swing" and ES.feel == "straight"
    assert ES.allowed_kinds == frozenset(styles.KINDS)


def test_old_top_level_fields_are_gone():
    assert not hasattr(CP, "leading_tone_rises") and not hasattr(CP, "seventh_falls")


def test_set_defaults_are_frozen():
    """A set or dict literal as a dataclass default raises at class creation (pre-flight q6, F15); the defaults are
    frozensets and default factories, and a profile's dict field is its own."""
    assert isinstance(CP.modes, frozenset) and isinstance(CP.voice_leading.nonchord_types, frozenset)
    assert CP.meter_groups is not styles.Style("x", {}, "PAC", frozenset(), frozenset()).meter_groups


def test_texture_follows_the_style():
    from scripts.music_symbolic import accomp
    assert accomp.texture_for("common_practice") == CP.texture
    assert accomp.texture_for("electro_swing") == ES.texture
    with pytest.raises(ValueError, match="no accompaniment texture for style 'polka_style'"):
        accomp.texture_for("polka_style")


def test_unknown_template_and_phrase_type_fail_at_check():
    form = styles.Form(templates=frozenset({"free", "rondo"}), phrase_types=frozenset({"period", "bar_form"}))
    problems = check_profile(replace(CP, form=form))
    assert any("rondo" in p for p in problems) and any("bar_form" in p for p in problems)
    assert any("hypermeter" in p for p in check_profile(replace(CP, form=styles.Form(hypermeter=3))))
