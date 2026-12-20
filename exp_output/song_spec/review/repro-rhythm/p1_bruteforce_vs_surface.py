"""p1: brute-force skeleton_unsingable against validate_surface's two skeleton rules.

For random small lines (meters 2/4 3/4 4/4 6/8 12/8, 1-3 bars, 1-3 chords per bar, rests and melismas),
enumerate every assignment of the skeleton's pitches to the line's note slots and ask validate_surface itself
whether the skeleton rules pass ("leaves its skeleton" and "must end on its skeleton's last note"). A pitch
outside the skeleton set can never help those two rules, so enumerating over the skeleton set is complete.
Compare with skeleton_unsingable(...) is None.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p1_bruteforce_vs_surface.py
"""
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import staged  # noqa: E402

NAMES = ["C4", "D4", "E4", "G4"]
DURS = [0.5, 1, 1.5, 2, 3, 4]


def surface_skeleton_ok(meter, chords, skel, rhythm, pitches):
    a = {"plan": {"meter": meter, "key": "C", "climax_line": 1, "lines": [{"bars": 1, "group": "A"}]},
         "harmony": {"lines": [{"chords": chords, "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": skel}]},
         "rhythm": {"lines": [{"rhythm": rhythm}]},
         "surface": {"lines": [{"pitches": " ".join(pitches)}]}}
    v = staged.validate_surface([None], a)
    return not any("leaves its skeleton" in x or "skeleton's last note" in x for x in v)


def random_case(rng):
    meter = rng.choice(["2/4", "3/4", "4/4", "6/8", "12/8"])
    bar = staged.METERS[meter] / 4
    nbars = rng.randint(1, 3)
    cpb = [rng.randint(1, 3) for _ in range(nbars)]
    chords = " | ".join(" ".join("C" for _ in range(c)) for c in cpb)
    skel = " | ".join(" ".join(rng.choice(NAMES[:rng.randint(1, 4)]) for _ in range(c)) for c in cpb)
    total, toks, t, prev = nbars * bar, [], 0.0, "~"
    while t < total - 1e-9:
        d = rng.choice([x for x in DURS if x <= total - t + 1e-9] or [total - t])
        kind = rng.choices(["n", "_", "~"], [6, 1, 2])[0]
        if kind == "_" and prev == "~":
            kind = "n"
        toks.append({"n": "", "_": "_", "~": "~"}[kind] + f"{d:g}")
        prev, t = kind, t + d
    return meter, chords, skel, " ".join(toks)


def main(n=3000, seed=1):
    rng = random.Random(seed)
    mism, checked, unsing = [], 0, 0
    while checked < n:
        meter, chords, skel, rhythm = random_case(rng)
        row = staged.rhythm_slots(None, {"rhythm": {"lines": [{"rhythm": rhythm}]}})[0]
        notes = [s for s in row if s[2] != "~"]
        if not notes or len(notes) > 8:
            continue
        checked += 1
        pts = staged.chord_points(meter, chords, skel)
        quick = staged.skeleton_unsingable(row, pts, staged.beat_eighths(meter)) is None
        pset = sorted(set(skel.replace("|", " ").split()))
        brute = any(surface_skeleton_ok(meter, chords, skel, rhythm, list(ps))
                    for ps in itertools.product(pset, repeat=len(notes)))
        unsing += not brute
        if quick != brute:
            mism.append((meter, chords, skel, rhythm, quick, brute))
    print(f"checked {checked} cases ({unsing} unsingable by brute force), {len(mism)} mismatches")
    for m in mism[:10]:
        print("  ", m)
    return mism


if __name__ == "__main__":
    main()
