"""Style profiles (scripts/music_spec/styles.py) and the electro-swing profile
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Testing*).

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged, styles  # noqa: E402


def test_staged_reexports_the_style_names():
    """Existing callers import these from staged; they must be the very objects styles.py owns (a test that adds a
    profile to staged.STYLES must reach the validators)."""
    for name in ("Cadence", "Style", "COMMON_PRACTICE", "STYLES", "style_of", "METERS"):
        assert getattr(staged, name) is getattr(styles, name)
