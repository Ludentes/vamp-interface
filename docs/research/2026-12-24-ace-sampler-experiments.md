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
