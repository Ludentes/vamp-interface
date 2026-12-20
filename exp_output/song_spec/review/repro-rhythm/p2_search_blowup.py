"""p2: how long skeleton_unsingable takes on the longest lines the earlier stages allow, when the answer is
"unsingable" and the cause sits at the end of the line (the search only learns it after trying every
assignment of the earlier chords).

The plan allows up to 4 bars a line and the harmony up to 2 chords a bar, so 8 chord points is the realistic
ceiling; the function itself takes any number, so 12 and 16 are shown too.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p2_search_blowup.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

PITCHES = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84, 86]


def case(meter, bars, cpb, note, rest_from):
    """Notes of length `note` eighths up to `rest_from`, then a rest to the end; distinct skeleton pitches."""
    bar = staged.METERS[meter] / 4
    row, t = [], 0.0
    while t < rest_from - 1e-9:
        row.append((t, note, "n", None))
        t += note
    row.append((t, bars * bar - t, "~", None))
    pts = [(b * bar + k * bar / cpb, "C", PITCHES[(b * cpb + k) % len(PITCHES)]) for b in range(bars)
           for k in range(cpb)]
    return row, pts


def timed(label, meter, bars, cpb, note, rest_from, budget=60):
    row, pts = case(meter, bars, cpb, note, rest_from)
    t0 = time.time()
    r = staged.skeleton_unsingable(row, pts, staged.beat_eighths(meter))
    dt = time.time() - t0
    print(f"{label:55s} points={len(pts):2d} notes={sum(s[2] != '~' for s in row):2d} -> {r!r:12s} {dt:8.3f} s")
    return dt


if __name__ == "__main__":
    # realistic ceiling: 4 bars x 2 chords; rest over the last chords so > a quarter have no note
    timed("4/4, 4 bars x 2 chords, eighths, rest over last 3 chords", "4/4", 4, 2, 1, 18)
    timed("12/8, 4 bars x 2 chords, eighths, rest over last 3 chords", "12/8", 4, 2, 1, 26)
    timed("12/8, 4 bars x 2 chords, 16ths, rest over last 3 chords", "12/8", 4, 2, 0.5, 26)
    # beyond what harmony allows (validate_harmony caps 2 chords a bar), the function is still exponential
    timed("4/4, 4 bars x 3 chords, eighths, rest over last 4 chords", "4/4", 4, 3, 1, 20)
    timed("4/4, 4 bars x 4 chords, eighths, rest over last 5 chords", "4/4", 4, 4, 1, 22)

    # random worst-case hunt within what the earlier stages allow: 4 bars, 2 chords a bar, 8 points,
    # notes mostly 0.5-1 eighth, rests sprinkled; skeleton pitches from a small set so notes get shared
    import random
    rng = random.Random(7)
    worst = (0.0, None)
    for _ in range(3000):
        meter = rng.choice(["4/4", "12/8", "6/8", "3/4"])
        bar = staged.METERS[meter] / 4
        row, t = [], 0.0
        while t < 4 * bar - 1e-9:
            d = min(rng.choice([0.5, 0.5, 1, 1, 1, 1.5, 2]), 4 * bar - t)
            row.append((t, d, rng.choices(["n", "_", "~"], [8, 1, 2])[0], None))
            t += d
        pts = [(b * bar + k * bar / 2, "C", rng.choice([60, 62, 64, 65, 67])) for b in range(4) for k in range(2)]
        t0 = time.time()
        staged.skeleton_unsingable(row, pts, staged.beat_eighths(meter))
        dt = time.time() - t0
        if dt > worst[0]:
            worst = (dt, meter, len(row))
    print("random 8-point lines: slowest", worst)
