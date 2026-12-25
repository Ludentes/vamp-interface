"""scripts/music_symbolic/build.py with our own English pronunciations (as 2026-12-23-jazz-en/scripts/build_en.py), plus this run's words."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_symbolic import build, stress
from exp_output.fundamentals_acceptance.jazz_en import english
stress.EN_LEXICON.update({**english.HAND, **english.INTENDED})
sys.exit(build.main())
