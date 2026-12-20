"""p5: confirm p4's one new infeasible case at full 32nd resolution, with melismas allowed.

en line 6 ('//xxx///xx', 10 syllables) in 3/4 x 2 bars (12 eighths; the plan floor is 11.1). Searches every
rhythm in 32nd steps (notes 0.25-8 eighths, rests 0.25-4, optional melisma notes after any syllable) against
validate_rhythm's word-independent rules, with and without the equal-run limit, and prints a witness.
A rest inside a word is allowed here (relaxation), so "infeasible" is a proof for the real validator.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p5_equal_run_32nds.py
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

U = 4  # units per eighth


def search(stressed, meter, bars, max_run, max_mel=4):
    total = int(round(U * bars * staged.METERS[meter] / 4))
    n, S = len(stressed), sum(stressed)
    max_off = max(k for k in range(S + 1) if (S - k) / S >= 0.8)
    DUR = range(1, 8 * U + 1)

    @lru_cache(maxsize=None)
    def syl(k, pos, notes, short, off, last, run, mel_left):
        """Place syllable k at pos. Returns a witness token list or None."""
        w = staged.weight(pos / U, meter)
        if stressed[k]:
            off += w < 0.5
            if off > max_off:
                return None
        elif w == 1.0:
            return None
        return after_note(k, pos, notes, short, off, last, run, mel_left, first=True)

    @lru_cache(maxsize=None)
    def after_note(k, pos, notes, short, off, last, run, mel_left, first, held=0):
        # choose this note's duration (a syllable note, or a melisma note when not first)
        for d in DUR:
            if pos + d > total:
                break
            r = run + 1 if d == last else 1
            if r > max_run:
                continue
            nn, ss = notes + 1, short + (d < U)
            p2, h2 = pos + d, held + d
            tok = ("" if first else "_") + f"{d / U:g}"
            if k == n - 1:
                rest = total - p2
                # more melisma, or finish
                if ss / nn <= 0.2 and h2 / U + min(rest / U, 2) >= 3:
                    return [tok] + ([f"~{rest / U:g}"] if rest else [])
                if mel_left:
                    w = after_note(k, p2, nn, ss, off, d, r, mel_left - 1, False, h2)
                    if w:
                        return [tok] + w
                continue
            if mel_left:
                w = after_note(k, p2, nn, ss, off, d, r, mel_left - 1, False, h2)
                if w:
                    return [tok] + w
            for rest in range(0, 4 * U + 1):
                if p2 + rest >= total:
                    break
                w = syl(k + 1, p2 + rest, nn, ss, off, d, r, mel_left)
                if w:
                    return [tok] + ([f"~{rest / U:g}"] if rest else []) + w
        return None

    for start in range(0, 4 * U + 1):
        w = syl(0, start, 0, 0, 0, 0, 0, max_mel)
        if w:
            return ([f"~{start / U:g}"] if start else []) + w
    return None


if __name__ == "__main__":
    L = staged.facts("data/song_spec/lyrics/umka.en.txt")[5]
    print(L.pattern, len(L.tokens), " ".join(L.tokens))
    for run in (99, 4):
        print(f"max_equal_run={run}:", search(tuple(L.stressed), "3/4", 2, run))
