"""Probe: per-line syllable counts the duration rule sees (v3, v3b; en, ru) and whether punctuation/dashes add syllables."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec.lyrics import load_lyrics
for v in ("v3", "v3b"):
    for l in ("en", "ru"):
        p = REPO / f"data/song_spec/lyrics/umka.{v}.{l}.txt"
        lyr = load_lyrics(p)
        for i in range(len(lyr.lines)):
            ss = lyr.line_syllables(i)
            print(v, l, i + 1, len(ss), "|".join(s.text for s in ss))
