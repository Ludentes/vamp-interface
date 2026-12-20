"""Compare our '+' stress marks in a RU lyric file with ruaccent (dictionary + homograph model).

Usage: uv run --no-project --with ruaccent python ru_stress_check.py <ru.txt> [...]
Prints every polysyllabic word whose marked stressed vowel index differs from ruaccent's, and any
word with ё where the mark is not on ё. Monosyllables are skipped (no choice of stress).
"""
import re, sys
from ruaccent import RUAccent

V = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"


def stress_index(word_marked: str):
    """Index (0-based, counted over vowels) of the vowel right after '+'."""
    n = 0
    w = word_marked.replace("-", "")
    for i, ch in enumerate(w):
        if ch == "+":
            return n
        if ch in V:
            n += 1
    return None


acc = RUAccent()
acc.load(omograph_model_size="turbo3.1", use_dictionary=True)
total = bad = 0
for path in sys.argv[1:]:
    print(f"== {path}")
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line[0] in "#[" or line.startswith("lang:"):
            continue
        ours = [w for w in re.findall(r"[\w+\-ёЁ]+", line) if any(c in V for c in w)]
        plain = " ".join(w.replace("+", "").replace("-", "") for w in ours)
        theirs = acc.process_all(plain).split()
        for o, t in zip(ours, theirs):
            nv = sum(c in V for c in o)
            if nv < 2:
                continue
            total += 1
            si, ti = stress_index(o), stress_index(t)
            if "ё" in o.lower():
                ti = sum(c in V for c in o.replace("+", "").replace("-", "").lower()[: o.replace("+", "").replace("-", "").lower().index("ё")])
            if si != ti:
                bad += 1
                print(f"  MISMATCH ours={o} ruaccent={t}")
print(f"checked {total} polysyllabic words, {bad} mismatches")
