---
status: live
topic: music-generation
---

# Heun, more steps and the authors' chunk mask (2026-12-24)

Three settings nobody had tried (`docs/number-guide/parameters.md`), approved by Kirill ("Run the experiments").

## Question

Does any of them make our covers better, at the same seeds and the same starting noise?

| Arm | What changes | Network runs per take |
|---|---|---|
| `base` | recipe: 8 steps, Euler, K = 3, chunk mask 1 | 5 |
| `heun` | Heun sampler: looks ahead before each step | 9 |
| `steps16` | 16 steps, start at step 6: the same starting noise level, twice as many, smaller steps | 10 |
| `mask2` | chunk mask 2 ("decide yourself"), the authors' value; ComfyUI sends 1 | 5 |

## Rule, written before any result

- Russian jazz, CHiAKi guide, seeds 1-8, jitter off, compared seed by seed with `base`.
- **Goes on** to the blues and the English song if SongEval or word recall or notes right improves with p < .05 and none of the three gets worse with p < .05, and clicks do not rise with p < .05.
- **Adopted** only if the same measure improves on at least one more song and nothing gets worse there. Then Kirill's ear decides.
- Three arms and several measures: one p just under .05 is expected by chance, so the second song is the real test.
- For scale: changing only the encoder's jitter moves recall by about 0.007 and SongEval by about 0.02 per seed.

## Result: none goes on

Medians of 8 seeds; p against `base`, seed by seed. Full table: `exp_output/number_guide/sampler_jazz/results/table.md`.

| Arm | Word recall | Notes right | SongEval | Clicks | Likeness to `base` (latent) |
|---|---|---|---|---|---|
| `base` | 0.94 | 88 % | 4.11 | 1 | 1 |
| `heun` | 0.93 (p .50) | 88 % | 4.07 (p .02) | 2 (p 1.0) | 0.991-0.995 |
| `steps16` | 0.93 (p .59) | 89 % | 4.06 (p .01) | 1.5 (p .50) | 0.990-0.996 |
| `mask2` | **0.00** (p .01) | **6 %** | **1.70** (p .01) | 0 | 0.61-0.64 |

- **Heun and 16 steps:** about twice the generator's work for the same song. The songs differ from `base` about as much as with other encoder jitter. SongEval falls a little on almost every seed, by 0.02-0.03 on average: a real
  direction, too small to hear, we think. **Our five Euler steps are enough.** Likely reason (inferred): this model was trained to take exactly these few steps, so its path is nearly straight between them.
- **Chunk mask 2 breaks the generator.** No words, no tune, worst scores we have seen. Keep 1.
- **The authors do not send 2 either.** `conditioning_masks.py` writes 2.0 into a true/false tensor (line 77; the tensor is made on lines 60 and 68), where it becomes true, that is 1. We ran that line to check. So
  the "difference between ComfyUI and the authors", open since our first node review, does not exist.

## Lessons

- Two of ten "never tried" ideas are closed and one was a misreading. Reading the code to the end first (what value reaches the network?) would have spared the third arm.
- More accurate solving is not the way to better sound here. Better: other inputs (guide, words, caption), the word heads, choosing among seeds, training.
- Not covered: fewer steps, other start levels, DCW (it changes the path on purpose, so it can still help), the larger model.
