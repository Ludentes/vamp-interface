"""scripts/music_symbolic/build.py with this song's own pronunciations (jazz_en/english.py: HAND, INTENDED) added to its English
lexicon for this run only; the shared file is not changed. Same arguments. Run from the repo root."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_symbolic import build, stress
from exp_output.fundamentals_acceptance.jazz_en import english
stress.EN_LEXICON.update({**english.HAND, **english.INTENDED})
sys.exit(build.main())
