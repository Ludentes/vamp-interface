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
