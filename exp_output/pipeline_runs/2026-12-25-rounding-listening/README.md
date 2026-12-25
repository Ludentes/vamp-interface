# The rounding switch and its listening set (2026-12-25)

Kirill: "Yes, add the switch and make the blind listening set". Why: `../2026-12-25-rounding-many-songs/README.md`.

**Switch:** `rounding` on the node `AceStepCoverControl` (`comfyui` = as before, the default; `authors`), and `--rounding` in
`exp_output/fundamentals_acceptance/scripts/run_cover.py`.

**Check in the real ComfyUI:** 24 of 24 takes with `authors` equal those of the earlier test patch, sample for sample; 8 of 8 blues takes
with `comfyui` equal the stored ones. The 24 copies were deleted afterwards.

**The current Russian blues (`bl_new`), eight seeds, medians, ComfyUI's against the authors' rounding:** notes right 0.857 / 0.829 (2 seeds up, 6 down, chance 0.11),
note starts 0.735 / 0.738, words 0.962 / 0.956, buzz number 9.0 / 12.2 dB (8 of 8 up). So the loss is smaller than in the older blues (0.873 to 0.797) and may be chance here.

**Listening set:** `exp_output/fundamentals_acceptance/listen_2026-12-25_rounding/` (not in git), made by `scripts/listening_set.py`. Six songs, three clips each, two of them the
same rounding. Set 1 is seed 2, set 2 is seed 5, fixed before any look at scores. Key: `results/listening_key.json`; all 36 clips were matched against their source takes.

**Rule, before listening:** the recipe changes to `authors` only if in both sets the odd clip is found clearly more often than by guessing (one in three) and `authors` is
preferred in more songs than `comfyui`. If the odd clip is not found, the ear hears no difference, and the better notes decide for `authors`.
A split between songs means: choose per song.
