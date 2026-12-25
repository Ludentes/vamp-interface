---
status: live
topic: music-generation
---

# ComfyUI rounds our guide to other codes than ACE's authors do (2026-12-24)

Found while writing the codes chapter of the number guide: in our jazz guide, digits 0 and 7 of the 8-level slots never appear in 328 codes.

## What the code does

- **Authors:** ACE-Step 1.5 uses `ResidualFSQ` from `vector_quantize_pytorch` (their lock file: 1.27.20; we read 1.27.21). It squashes the six numbers once with a soft `tanh`, then **clips** them to -1...1 and rounds (`bound_hard_clamp = True`).
- **ComfyUI:** `comfy/ldm/ace/ace_step15.py`, class `FSQ`, does the same soft `tanh`, then **a second `tanh`** instead of the clip. It accepts the argument `bound_hard_clamp=True` but does not pass it on to the rounding.
- **Effect:** the second `tanh` cannot exceed 0.81 (8 levels) or 0.85 (5 levels), so the outer levels of the 8-level slots are out of reach and other digits move inwards.

This touches every cover made in ComfyUI, stock node or ours, because both make codes from audio with this function. Plain songs are not touched: there the planner writes the codes.

## Tests, and the rule written before the results

1. **Silence.** ComfyUI pads missing codes with the constant 35847, digits 7, 0, 0, 0, 4, 2. If the authors' rounding turns the silence latent into 35847 and ComfyUI's does not, the authors' rounding is the right one.
2. **The planner.** ACE's own planner learned from codes made in training. If it writes digits 0 and 7, the training used them.
3. **Covers.** Same takes, same seeds, jitter off, only the rounding changed (`cover_lab.py`, arm `authors=round:clip`): Russian jazz, Russian blues, English jazz, 8 seeds each.
   - **Adopt** if tests 1 and 2 support the authors' rounding and no song gets worse in word recall, notes right, SongEval or clicks with p < .05. It is a bug fix, so it does not need to be better, only not worse.
   - If a song gets worse, both versions go to Kirill's ear, and the recipe stays as it is until then.

## Results

**Tests 1 and 2 say the authors' rounding is the right one.** The silence latent becomes 35847 in 99.3 % of the codes with their rounding and never with ComfyUI's (it gives 35918). ACE's planner uses digits 0 and 7 all the time: in 300 codes, 78 zeros and 62 sevens in the first slot.

**Our guide changes a lot:** only 0.6 % of its codes stay the same. The hints made from them stay 0.91 alike (cosine), because most digits move by one step.

**Covers** (medians of 8 seeds, p from a paired test):

| Song | Rounding | Words | Notes right | Tune (kappa) | Ringing, dB | Clicks | SongEval |
|---|---|---|---|---|---|---|---|
| Russian jazz | ComfyUI | 0.94 | 0.892 | 0.37 | 6.69 | 1 | 4.11 |
| | authors | 0.94 (p .59) | 0.914 | 0.40 (p .20) | **5.65 (p .01)** | 1 (p .66) | 4.05 (p .21) |
| Russian blues | ComfyUI | 0.89 | 0.873 | 0.31 | 6.95 | 6 | 4.14 |
| | authors | **0.85 (p .02)** | **0.797** | **0.25 (p .01)** | 7.70 (p .41) | 8 (p .06) | 4.13 (p .18) |
| English jazz | ComfyUI | 0.91 | 0.876 | 0.46 | 7.21 | 2 | 4.16 |
| | authors | 0.89 (p .44) | 0.909 | 0.49 (p .12) | **6.60 (p .02)** | 2 (p .59) | 4.22 (p .26) |

"Notes right" has no p-value. In the blues the two ranges over 8 seeds do not touch (0.738-0.841 against 0.865-0.937).

**Buzz goes up in every song.** Our measure of metallic buzz (`hf_hnr_db`, how tonal the voice is at the top; lower is better, limit 8) rises from 7.25 to 8.77, from 7.80 to 9.57 and from 6.99 to 8.91, each p .01. All three medians cross the limit. The limit is provisional: it was set from one verdict by ear.

## Decision, by the rule above

**Not adopted. The recipe stays as it is.** The blues lost tune, and words for one recogniser (GigaAM .89 → .85, p .02) but not for the other (Whisper .89 → .88, p .44). Both versions go to Kirill's ear: `exp_output/fundamentals_acceptance/listen_2026-12-24_rounding/`.

- The two jazz songs lean the other way: a little more of the tune (in English pitch accuracy .63 → .66, note starts .73 → .76, both p .01) and less ringing. Ringing and buzz disagree, so the numbers cannot say which sounds cleaner.
- **We do not know why the blues suffers.** Correct codes should help. Guesses, none tested: our other settings were chosen with ComfyUI's rounding in place; the blues guide sits on more extreme values; the blues guide's blue notes and slides fit the codes worse.
- Many numbers were compared, so a single p of .02 is weak. The blues verdict rests mainly on notes and tune; the loss of words is not confirmed by the second recogniser. **Checked by a reviewer** with ACE's weights in the authors' library (`vector_quantize_pytorch` 1.27.21): same codes, silence 99.3 % against 0 %. Which version the authors trained with is unknown.

## More songs, 2026-12-25

Ten recordings of six other songs, eight seeds: the authors' rounding keeps about 7 points more right notes in all six (0.857 to 0.925), words level, buzz about 3 dB up.
The same swap inside DEMON gives the same change (`exp_output/pipeline_runs/2026-12-25-rounding-many-songs/README.md`). So the blues above looks like the exception, and the decision is open again. The switch is in our node (`rounding`), the blind set waits for Kirill (`exp_output/pipeline_runs/2026-12-25-rounding-listening/README.md`). The blues with its current words loses less: 0.857 to 0.829, chance 0.11.

## What to know from now on

- Everything we measured about codes before today (which digits carry pitch, for example) was measured with ComfyUI's rounding.
- A second trap in the same class, known since 2026-12-20 and avoided by our node: ComfyUI also returns the code's *number*, but computes it in 16-bit. At 4.2 s it returns 42752 instead of 42662. Only 0.3 % of the numbers are exact. Covers use the values, not the number, so they are safe. Anyone who saves the numbers and decodes them later gets a different guide (0.74 alike).
- Telling the ComfyUI makers would be a public post, so it waits for Kirill's word.
