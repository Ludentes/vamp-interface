"""Probe: validate_plan accepts bar counts that make validate_rhythm unsatisfiable, and the runner never goes
back to the plan. Lower bound on a line's length under the rhythm rules: at most 20 % of notes shorter than an
eighth (shortest 0.25), the rest >= 1 eighth, the last syllable needs held+breath >= 3 (so >= 2 more eighths).
Also shows on the real RU lyrics that the plan check forces verse line 4 and chorus line 6 (1-based) to share a
melody (similar_lines pairs them across sections)."""
import math
from _common import staged

L = staged.facts(staged.REPO / "data/song_spec/lyrics/umka.ru.txt")


def min_eighths(n):
    best = 1e9
    for s in range(n):                       # s short syllables (0.25), n - s long (1)
        if s <= 0.2 * n:
            best = min(best, 0.25 * s + (n - s) + 2)   # +2: breath after a 1-eighth last note
    return best


groups = ["A", "A'", "A", "B", "C", "B", "D", "D'"]
for meter, bars in [("3/4", 2), ("6/8", 2), ("2/4", 3), ("4/4", 1)]:
    plan = {"meter": meter, "key": "Cm", "bpm": 80, "climax_line": 4,
            "lines": [{"bars": bars, "group": g} for g in groups]}
    v = staged.validate_plan(L, {"plan": plan})
    have = bars * staged.METERS[meter] / 4
    bad = [l.index + 1 for l in L if min_eighths(len(l.tokens)) > have]
    print(f"{meter} x {bars} bars = {have:g} eighths/line: plan violations={v}; lines that can never pass "
          f"rhythm: {bad} (need >= {[min_eighths(len(l.tokens)) for l in L]})")

plan = {"meter": "4/4", "key": "Cm", "bpm": 80, "climax_line": 4,
        "lines": [{"bars": 2, "group": g} for g in ["A", "A'", "A", "B", "C", "E", "D", "D'"]]}
print("chorus line 6 given its own melody E:", staged.validate_plan(L, {"plan": plan}))
