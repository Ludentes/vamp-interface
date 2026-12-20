---
status: live
topic: music-generation
---

# ACE-Step lyric-coverage score (AAS): adopted for best-of-N (2026-12-20)

Model direction 1 of `2026-12-20-music-studio-pipeline-design-v2.md`. Built by a subagent as our own ComfyUI
node, `comfyui/custom_nodes/ace_lyric_coverage/` (live copy in `~/w/ComfyUI/custom_nodes/`), on this PC (RTX 5090,
ACE-Step 1.5 turbo AIO, sha256 checked). Full report, data and scripts: `exp_output/ace_aas/report.md`.

## Result

64 songs (two lyric sets × EN/RU × 16 seeds, shard-run settings), checked against Whisper large-v3, which never
sees the lyrics:

- **Song level:** Spearman 0.85 / 0.83 (full song EN/RU), 0.86 / 0.70 (umka EN/RU) between `dit_score` and
  Whisper word recall. `lm_score` is much weaker (0.15–0.69).
- **Best of 8** (seeds fixed in advance): the pick ranks 2, 3, 1, 2 of 8 by Whisper (random: 4.5); its Whisper
  recall beats the group mean every time (0.92 vs 0.84, 0.75 vs 0.62, 0.77 vs 0.49, 0.90 vs 0.75).
- **Line level** (832 lines): AUROC 0.91 for coverage; the pre-set rule "coverage < 0.5" flags skipped lines with
  precision 0.99 but recall 0.51.
- **Cost:** about 0.3 s and 0.15 GB VRAM per song on top of generation; reproducible to the bit.

The port matches upstream bit for bit on 20 inputs, and its captured attention reproduces ComfyUI's own
cross-attention within 0.33 %. A code review found that v1 scored two rows in one batch, which gave one row two
timbre tokens; v2 runs two single passes and asserts the attention length. All numbers above are v2.

## Decision

Adopt `dit_score` to rank seeds on the ACE route (best of 8) and flag lines with coverage < 0.5. The ACE route
is now the comparison route behind the symbolic one (see the build decisions doc), so this goes into the ACE
driver when that route is next used. Open: a mean-peak threshold validated on separated vocals; stock ComfyUI
has the same two-row timbre quirk whenever CFG batches cond and uncond (not turbo at cfg 1).
