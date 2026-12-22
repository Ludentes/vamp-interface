# Spike: which change brings back the Russian words on the jazz acceptance song (2026-12-22)

Answer: **(a) the band texture in the guide.** The vocal-only guide takes K=3 median recall from 0.09 to 0.82 (all 8 seeds at 0.68 or
above, median 0 skipped lines). Swing alone (A2) and the caption alone (A4) do not.

Everything not named in an arm is identical to the baseline cell: jazz_ru_a1 +5, Awata pexp60fixvib, K=3, cs 1.0, acute
lyrics, seeds 1-8, ACE settings from `run_cover.py` (copied via a wrapper, same workflow), harness v1.4.

## Control

Seeds 1 and 2 of the baseline re-made (`ctl_k3_s1/2`). Seed 2: audio bit-identical to the stored take (max abs diff 0.0),
same recall 0.023, skipped 7. Seed 1: the audio differs (correlation 0.96, GPU run-to-run jitter on the first job after
the server starts); recall 0.091 -> 0.159 (GigaAM; Whisper 0.114 -> 0.091), skipped 6 -> 4, kappa 0.701 -> 0.716.
So the baseline reproduces within jitter (seed spread of the baseline itself is 0.02-0.43); a single seed's recall moves
by up to about 0.07 between identical runs.

## Table (K=3, seeds 1-8, primary recall = GigaAM, Whisper alongside)

| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped lines (median) | kappa (median) | ACE aas coverage (median) | cover swing (median) |
|---|---|---|---|---|---|---|---|
| baseline (stored) | 0.68 / 0 | 0.091 (0.02-0.43) | 0.091 / 0.091 | 6.0 | 0.750 | 0.588 | 1.45 |
| A1 vocal-only guide (`--acc none`) | 0.75 / 0 | **0.818** (0.68-0.84) | 0.818 / 0.818 | 0.0 | 0.712 | 0.888 | 1.08 |
| A2 straight guide, band kept | 0.82 / 0 | 0.205 (0.11-0.55) | 0.205 / 0.205 | 4.0 | 0.768 | 0.801 | 1.05 |
| A3 vocal-only straight guide | 0.80 / 0 | **0.806** (0.70-0.91) | 0.806 / 0.795 | 0.0 | 0.753 | 0.888 | 1.05 |
| A4 neutral caption, original guide | 0.68 / 0 | 0.319 (0.16-0.48) | 0.319 / 0.398 | 3.0 | 0.784 | 0.861 | 1.10 |

Per-seed recall (seeds 1-8):
- baseline [0.091, 0.023, 0.273, 0.432, 0.227, 0.091, 0.023, 0.045]
- A1 [0.818, 0.682, 0.818, 0.841, 0.818, 0.818, 0.750, 0.705]
- A2 [0.205, 0.205, 0.545, 0.364, 0.182, 0.250, 0.136, 0.114]
- A3 [0.795, 0.795, 0.705, 0.773, 0.841, 0.886, 0.818, 0.909]
- A4 [0.477, 0.273, 0.364, 0.364, 0.409, 0.159, 0.227, 0.182]

Table file: `results/table.md` (made by `scripts/aggregate.py`).

## Reading

- Recall is lost **inside ACE, not in the guide**: all four guides score 0.68-0.82 recall with 0 skipped lines. With the
  band in the guide, ACE drops to 0.09-0.2; without it, ACE keeps 0.8, as for the modal song (0.92).
- A1 and A3 (no band) are the only arms that move the median beyond seed spread: every seed of both (min 0.68) beats the baseline's best seed (0.43). A1 vs A3 differ by 0.01: straight vs swung is irrelevant
  once the band is gone, so (c) is excluded.
- A2 (straight, band kept) 0.205: higher than the baseline median but inside its range (0.02-0.43, and A2 s3 = 0.55 is one
  outlier seed); 4 lines still skipped. Swing is not the cause, so (b) is excluded. Side finding: the straight guide is
  more intelligible by itself (guide recall 0.82 vs 0.68), so swing costs some guide intelligibility but little in the cover.
- A4 (neutral caption): median 0.32, 3 skipped lines, aas 0.86. A partial effect of the genre prior (about +0.2 over the
  baseline, with overlapping seed ranges), nowhere near the 0.8 of the no-band arms. (d) is a secondary contributor, not the
  fix. A1 with a neutral caption was not run.
- ACE aas coverage follows recall (0.59 baseline, 0.89 for A1/A3).

## Caveat that matters: the covers stopped swinging

Cover swing ratio (swing_probe.py on the mix, same rule as the electro-swing run): baseline 1.45, but A1 1.08, A3 1.05, A2
1.05, A4 1.10. A1 keeps the swung vocal timing in its guide, yet its cover measures about 1.08. Two readings, not separated
here: the probe reads the band's off-beats, and ACE's own band does not swing without the guide's band to copy (consistent
with "ACE does not swing from the caption"); or the vocal-only guide's swing is not copied. The probe on the vocal-only
guides themselves is not valid (ratio 0.97, tempo 143 found: no band onsets to track). A2 (straight band guide) also
reads 1.05, and A4 (original guide, neutral caption) reads 1.10 although its guide swings at 1.39, so the caption's jazz words
also contribute to the swing a cover shows, or the probe is noisy near 1.0. Needs an ear check and a vocal-only swing
measure (onset timing of the separated vocal) before anyone claims the A1 covers swing or do not.

## What it changes

Guides for band-textured styles (jazz walking bass + comping + brushes) go out vocal-only, or with a thinner band, for Russian
words. Recall is then restored (0.8). The cost is that ACE then plays its own band and the cover's swing measured about 1.05-1.1
rather than 1.45: the trade-off for jazz is words against swing, and the next test is a thinner band (bass and ride only, no
rootless comping in the vocal register) to see whether swing and words can both be kept. The caption change is not needed.

## What was not isolated

Which band element (comping in the vocal register, walking bass, brushes) causes the loss: A1 removes all three at once.
Top note, section tags and lyric density were out of scope.

## Files

- `scripts/spike_build.py`: scratch wrapper that forces `feel.feel_for` to straight inside the build process (no change to
  `scripts/`). `scripts/build_guide_straight.sh`: build_guide.sh with that wrapper and the output in `straight/`.
- `scripts/run_cover_spike.py` (adds caption `neutral_dry`: "dry close-mic female vocal, piano, minimal reverb, intimate, {bpm} bpm"),
  `scripts/run_arms.sh`, `scripts/guides.sh`, `scripts/aggregate.py`.
- `takes/`, `aas/`, `results/harness/` (per-take harness JSONs), `results/guide_a1..a3.json`, `results/swing.json`,
  `logs/`. Guide audio and covers under `guides/`, `guides_straight/`, `straight/`, `audio/` are git-ignored.
  A4's guide is the baseline guide (`diagnosis_recall/guide_jazz.json`).
- Note: `logs/guide_a1.log` and `guide_a3.log` were overwritten by the guide-scoring logs (the build outputs are in the
  guide JSONs); the guide-building commands are as in `guides/` names (`guide.py --acc none`, then `make_guides.py orig`).
