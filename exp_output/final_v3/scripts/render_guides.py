"""Moved to scripts/music_symbolic/guide.py (production code since the electro-swing build, 2026-12-21).
This wrapper keeps the old command line working: python render_guides.py BUILD_DIR NAME OUT_DIR [--acc ...]."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.music_symbolic.guide import *  # noqa: E402,F401,F403
from scripts.music_symbolic.guide import main  # noqa: E402

if __name__ == "__main__":
    main()
