"""Probe (review 2, Low): score_spec's cadence score still rejects a major tonic closing a minor key, which the
electro_swing stage validator accepts (fix report, *Nits*: "Minor keys still accept a major tonic"). A staged-valid
electro ending in Cm on C6 scores 0 for that cadence. Fails now.

Run: uv run --no-project --with pytest --with pronouncing --with numpy --with music21 python -I -m pytest \
    exp_output/electro_swing/review/probes2/test_minor_key_major_tonic_cadence.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests/music_spec"))

from scripts.music_spec import score_spec, staged  # noqa: E402
from test_electro_review import MINOR, es_harmony, spec_from_lead  # noqa: E402


def test_validator_accepts_a_major_tonic_in_a_minor_key(tmp_path):
    L, a = es_harmony(tmp_path, "Cm", MINOR + [("Cm | G7 C6", "PAC")])
    assert staged.validate_harmony(L, a) == []  # passes: the minor-key exception


def test_cadence_score_agrees_with_the_validator(tmp_path):
    body = "chords: Cm | G7 | {f}\nthe:Eb4:2 light:G4:2 is:Eb4:4 low:C4:16"
    minor_tonic = spec_from_lead(tmp_path, body.format(f="Cm"), key="Cm", style="electro_swing")
    major_tonic = spec_from_lead(tmp_path, body.format(f="C6"), key="Cm", style="electro_swing")
    cm = score_spec.harmony_scores(minor_tonic)["cadence"]
    c6 = score_spec.harmony_scores(major_tonic)["cadence"]
    assert cm == pytest.approx(1.0)
    assert c6 == pytest.approx(cm), (cm, c6)  # fails now: 1.0 vs 0.0
