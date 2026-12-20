"""p4: does the new equal-run limit (max_equal_run = 4) make any line the plan accepts impossible to rhythm?

For every real lyric line (umka.en, umka.ru) and every meter x bar count that validate_plan accepts for it, a
DP searches for a rhythm that passes validate_rhythm's word-independent rules:
  stressed syllables on beats >= 80 %; no unstressed syllable on a downbeat; <= 20 % of notes under an eighth;
  the last syllable held (end_dur + min(rest, 2) >= 3); at most `run` equal lengths in a row (rests skipped,
  as validate_rhythm skips them).
Durations are multiples of half an eighth (notes 0.5-8, rests 0.5-4, a rest allowed before any syllable),
no melismas. Rests inside words are allowed here (a relaxation). The search space is a subset of what the
validator allows in durations (32nds are skipped), so "infeasible" here is strong evidence, not proof.
The point is the comparison: feasible without the run rule but not with it.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p4_equal_run_feasibility.py
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402


def feasible(stressed, meter, bars, max_run):
    bar = staged.METERS[meter] / 4
    total = int(round(2 * bars * bar))          # in half-eighths
    n = len(stressed)
    S = sum(stressed)
    max_off = max(k for k in range(S + 1) if S == 0 or (S - k) / S >= 0.8) if S else 0
    max_short = max(k for k in range(n + 1) if k / n <= 0.2)

    @lru_cache(maxsize=None)
    def go(k, pos, short, off, last, run):
        # place syllable k at pos (rests before it handled by the caller loop)
        if k == n:
            return False
        w = staged.weight(pos / 2, meter)
        if stressed[k]:
            o = off + (w < 0.5)
            if o > max_off:
                return False
        else:
            o = off
            if w == 1.0:
                return False
        for d in range(1, 17):
            if pos + d > total:
                break
            r = run + 1 if d == last else 1
            if r > max_run:
                continue
            s = short + (d < 2)
            if s > max_short:
                continue
            if k == n - 1:
                rest = (total - pos - d) / 2
                if d / 2 + min(rest, 2) >= 3:
                    return True
                continue
            for rest in range(0, 9):
                if pos + d + rest >= total:
                    break
                # a rest between notes does not reset the run in validate_rhythm (rests are skipped)
                if go(k + 1, pos + d + rest, s, o, d, r):
                    return True
        return False

    return any(go(0, start, 0, 0, 0, 0) for start in range(0, 9) if start < total)


def main():
    found = []
    for lang in ("en", "ru"):
        for L in staged.facts(f"data/song_spec/lyrics/umka.{lang}.txt"):
            for meter in ("2/4", "3/4", "4/4", "6/8", "12/8"):
                for bars in range(1, 5):
                    if bars * staged.METERS[meter] / 4 < staged.min_eighths(len(L.tokens)):
                        continue
                    without = feasible(tuple(L.stressed), meter, bars, 99)
                    with_ = feasible(tuple(L.stressed), meter, bars, 4)
                    if without and not with_:
                        found.append((lang, L.index + 1, L.pattern, meter, bars))
                    if not without:
                        print(f"  (already infeasible before the run rule: {lang} line {L.index + 1} {meter} x{bars})")
    print(f"{len(found)} plan-accepted (line, meter, bars) combos made infeasible by the equal-run rule:")
    for f in found:
        print("  ", f)


if __name__ == "__main__":
    main()
