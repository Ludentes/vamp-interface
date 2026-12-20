"""Lyric-only probe for v3 Umka texts.

Usage: python lyric_probe.py <en.txt> <ru.txt>
Reports per line: syllables, stress pattern, meter fit against the section's foot, line-end vowel;
the staged.py lyric facts (similar_lines pairs, rhythm_feasible at 1/2 bars of 4/4), the loader's
dictionary_problems, and the EN/RU line-by-line match (syllables, pattern agreement).
"""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_spec.lyrics import load_lyrics, dictionary_problems  # noqa: E402
from scripts.music_spec import staged  # noqa: E402

FEET = {"iamb": (2, 2), "trochee": (2, 1), "anapest": (3, 3), "dactyl": (3, 1)}  # (period, first stressed pos 1-based)


def best_foot(pattern: str):
    """Foot whose strong positions best explain the stresses: score = stresses on strong / all stresses,
    minus strong positions left empty at the line end is ignored (pyrrhics allowed)."""
    best = None
    for name, (per, first) in FEET.items():
        strong = {i for i in range(len(pattern)) if (i + 1 - first) % per == 0 and i + 1 >= first}
        st = [i for i, c in enumerate(pattern) if c == "/"]
        if not st:
            continue
        off = [i + 1 for i in st if i not in strong]
        score = 1 - len(off) / len(st)
        if best is None or score > best[1]:
            best = (name, score, off)
    return best


def line_end_vowel(tokens):
    last = tokens[-1]
    v = re.findall(r"[aeiouyаеёиоуыэюя]+", last)
    tail = re.sub(r".*[aeiouyаеёиоуыэюя]", "", last)
    return f"{last} (vowel {v[-1] if v else '?'}, coda '{tail}')"


def report(path):
    lines = staged.facts(path)
    lyr = load_lyrics(path)
    print(f"\n== {path}  ({len(lines)} lines, {sum(len(l.tokens) for l in lines)} syllables)")
    print("dictionary_problems:", dictionary_problems(lyr) or "none")
    sec = None
    for l in lines:
        if l.section != sec:
            sec = l.section
            print(f"[{sec}]")
        foot, score, off = best_foot(l.pattern)
        fn_on_strong = ""
        feas = {b: staged.rhythm_feasible(tuple(l.stressed), "4/4", b, 4, 0.8, 0.2) for b in (1, 2)}
        print(f" {l.index + 1:2d} {len(l.tokens):2d}syl {l.pattern:<12} {foot:<8} fit={score:.2f} off={off or '-'} "
              f"fits1bar={feas[1]} fits2bar={feas[2]} end={line_end_vowel(l.tokens)} punct='{l.end_punct}'")
    pairs = staged.similar_lines(lines)
    print("similar_lines (melody-sharing candidates):", pairs)
    return lines


def compare(en, ru):
    print("\n== EN/RU line match")
    for a, b in zip(en, ru):
        n = max(len(a.pattern), len(b.pattern))
        agree = sum(x == y for x, y in zip(a.pattern, b.pattern)) / n
        flag = "" if len(a.pattern) == len(b.pattern) and agree >= 0.75 else "  <-- differs"
        print(f" {a.index + 1:2d} EN {a.pattern:<12} RU {b.pattern:<12} agree={agree:.2f}{flag}")


if __name__ == "__main__":
    en = report(sys.argv[1]); ru = report(sys.argv[2]); compare(en, ru)
