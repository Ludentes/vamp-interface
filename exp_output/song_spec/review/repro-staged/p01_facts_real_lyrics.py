"""Probe: staged.facts() on the real EN and RU lyrics. Prints per-line facts and flags suspicious ones."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged
for lang in ("en", "ru"):
    L = staged.facts(staged.REPO / f"data/song_spec/lyrics/umka.{lang}.txt")
    print("==", lang)
    for l in L:
        print(l.index, l.section, len(l.tokens), l.pattern, repr(l.end_punct))
        print("   ", " ".join(t.upper() if s else t for t, s in zip(l.tokens, l.stressed)))
        print("    function words:", [t for t, f in zip(l.tokens, l.function_word) if f])
    print("similar:", staged.similar_lines(L))
    print("section ends:", sorted(staged.ends_of_sections(L)))
