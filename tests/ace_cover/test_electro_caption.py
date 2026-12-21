"""The electro_swing caption for the ACE cover driver (design docs/superpowers/specs/
2026-12-21-electro-swing-profile-design.md, *Caption*): genre words only, the guide's bpm filled in, and the
existing captions unchanged.

Run: uv run --no-project --with pytest --with pronouncing python -I -m pytest tests/ace_cover/test_electro_caption.py -q
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("ace_common", REPO / "exp_output/final_v3/scripts/ace_common.py")

WANT = ("electro swing, swing house, brass section, horn stabs, upright piano, vinyl crackle, four on the floor, "
        "sidechain, 1920s jazz vocal, 122 bpm")


def test_electro_swing_caption_text_and_bpm():
    assert C.caption("electro_swing", 122) == WANT
    assert C.caption("electro_swing", 117.5).endswith("1920s jazz vocal, 117.5 bpm")


def test_electro_swing_caption_names_no_one():
    """Genre words only: no capitalised word (an artist or a band would be one)."""
    text = C.caption("electro_swing", 122)
    assert text == text.lower()


def test_existing_captions_unchanged():
    assert C.caption("capA_dry", 70).endswith("bright, wintry, New Year, 70 bpm")
    assert "{bpm}" not in "".join(C.caption(k, 66) for k in C.CAPTIONS)


def test_run_cover_offers_the_caption():
    src = (REPO / "exp_output/ace_ru_cover/scripts/run_cover.py").read_text()
    assert 'choices=list(C.CAPTIONS)' in src and "noise_start" in src
    assert "electro_swing" in C.CAPTIONS
