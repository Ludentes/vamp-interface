# Parameter inventory: done

The inventory has 136 entries with 114 evidence items. The checker exits 0 with no problems. Nothing is committed, and I ran no GPU work and no covers.

**Files, all in /home/newub/w/vamp-interface/exp_output/number_guide/parameters/**
- `inventory.json`: the inventory. Beyond the requested fields, entries carry:
  - `set_match` / `used_match`: the text expected on the referenced line.
  - `confirmed_in_run`: 20 values checked against the chiA_s6 workflow.
  - `dead` and `conflict`, where they apply.
- `check_inventory.py`: the checker. I broke one line reference and one evidence number on purpose, and it caught both.
- `build_inventory.py` and `inv_lib.py`: helpers I added. They look up line numbers from text, so after a code change re-run `python3 build_inventory.py`, then `python3 check_inventory.py`.
- `progress.md`

**What the checker does and does not prove.** It proves the line exists and holds the text, and that each quoted number appears somewhere in the cited document. It does not prove my reading of the evidence, or the free-text fields (`affects`, `how_to_use`, `too_far_sign`). Many of those are judgement, especially for never-tried settings. It also prints 15 "LOOK" lines, which are weak automatic matches. I looked through them and saw nothing wrong.

The new encoder jitter setting is included (`encoder_jitter`, `jitter_seed`), with line numbers from the changed files. chiA_s6 is marked as made with the old stock noise.

## Counts

| Stage | Total | Tested | Authors | Inferred | Never tried |
|---|---|---|---|---|---|
| score/style profile | 17 | 8 | 0 | 8 | 1 |
| lyrics | 5 | 5 | 0 | 0 | 0 |
| guide singer | 11 | 7 | 1 | 2 | 1 |
| guide band and mix | 13 | 7 | 0 | 5 | 1 |
| sound-to-latent | 4 | 3 | 1 | 0 | 0 |
| codes | 5 | 2 | 1 | 0 | 2 |
| words and caption | 12 | 5 | 2 | 0 | 5 |
| generator/sampler | 12 | 3 | 4 | 0 | 5 |
| latent-to-sound | 4 | 0 | 0 | 2 | 2 |
| final loudness | 6 | 1 | 0 | 5 | 0 |
| judges and thresholds | 18 | 16 | 0 | 2 | 0 |
| seeds | 5 | 3 | 0 | 0 | 2 |
| training/LoRA | 11 | 0 | 0 | 0 | 11 |
| settings we never touch | 13 | 0 | 0 | 0 | 13 |
| **All** | **136** | **60** | **9** | **24** | **43** |

- "Tested" sometimes means on/off or one comparison, not a sweep. Carving depth, for example, was only ever 10 dB. For most gates it means the threshold was checked on degraded audio.
- 14 entries are marked dead and 27 carry a conflict note.

## Most surprising facts
- **The sampler has never been varied.** About 1,800 saved ACE workflows all use 8 steps, euler, simple, cfg 1.0 and shift 3.0.
- **We run without an author default.** Upstream switches on DCW, a per-step correction, for turbo. ComfyUI has no such code.
- **Many dials in our cover graph do nothing:**
  - The shift node sets 3.0, which the model already has.
  - The planner's cfg, temperature, top-p, top-k, min-p and that node's seed are unused, because the planner is off in covers.
  - The negative prompt is unused at cfg 1.0.
  - The empty latent is unconnected when K is above 0.
  - `timbre_crop` has no effect without a voice reference.
- **Covers get no mastering:** no EQ, compressor or limiter. The -14 LUFS master belongs only to our own synthetic build. Listening files are only gain-matched.
- **chiA_s6 peaks at full scale (1.0)**, so check it for clipping.
- **ComfyUI has a hidden volume guard after decoding.** It did not act on the eight chiA jazz takes: their standard deviation is 0.109-0.140, and the guard starts at 0.2.
- **Tempo, key and time signature always followed the guide or the default.** Bpm and key matched the guide in all 1,107 cover takes whose guide file could be read. Time signature was "4" in all 1,127 cover graphs. Their effect is unknown.
- **The encoder's jitter is an author default too.** Upstream also samples it, so it is not a ComfyUI quirk.

## Contradictions between docs, recipe and code
- **K:** the recipe says default 2, and both 2 and 3 for new songs. The 2026-12-23 jazz, blues and English scripts run 3 only. The driver's default is 0.
- **Other driver defaults** differ from the recipe: plain lyrics, 4 seeds, and a caption that names Chopin despite the no-artist-names rule.
- **Tessitura:** the code default is 64, the recipe says 67. The E4 floor is not enforced; the composer allows notes down to A3.
- **Stress marks:** recall went 0.36 to 0.57 at K=0 (12 seeds), but there was no difference at K=2 (newer, 8 seeds). The recipe cites the newer doc, which lists lyric form under "no effect".
- **English guide voice:** the recipe still says Awata, which may not be sold. The 2026-12-24 test has CHiAKi at 0.902 word recall against 0.859. `2026-12-21-ace-steered-pipeline.md` still says Awata's licence allows commercial use.
- **Guide band:** the recipe holds both the old voice-only row and the new carved-band row. The old row's carved-band dropout count (3 of 8) was corrected to 4 of 8, or 6 of 8 over the whole take.
- **Cover strength at K=3:** `2026-12-22-ace-cover-input-math.md` says any strength under 0.5 means the codes are never used. ComfyUI and upstream both count the share on the 5 remaining steps, so 0.4 still gives 2 steps. This is from reading code, not a run.
- **Voice reference:** `exp_output/final_v3/report.md` blames it for a kappa drop to 0.19. Its own table shows that only at strength 0.85, not at 1.0, and later tests found no effect.
- **Melody gate (kappa at least 0.50):** the recent CHiAKi and Awata cells all have medians of 0.30-0.48, so they fall below a "validated" gate.
- **Ranking:** `exp_output/fundamentals_acceptance/scripts/picks.py` guesses K from the file name and would label the chiA takes K=2. It also ignores dropouts and the product name.
- **Time signature:** `make_guides.py` drops this field from `_full.json`, and the driver does not add the meter to the caption. A 3/4 or 6/8 song would silently be sent as 4.
- **Unsupported option:** `run_cover.py --source raw` passes an input our node does not have.

## Ten never-tried settings most likely to matter
The order is my judgement.
1. **DCW:** on by default for turbo upstream, missing here. Needs a sampler wrapper.
2. **Heun sampler:** only a name change in our graph, for a more accurate path in 5 steps.
3. **More steps or our own step list:** extra steps between 0.83 and 0.5, keeping the same start noise.
4. **Chunk mask 2.0:** upstream feeds 2.0, ComfyUI 1.0. Open since the first node review.
5. **Lyric push:** stronger word attention, only in the seven reading heads. Aimed at lost words.
6. **Repaint:** re-sing one lost line or the name instead of rejecting the take.
7. **The 4-billion xl-turbo model:** also 8 steps. The authors claim higher quality, and it needs about 20 GB without offload.
8. **Velocity limit and smoothing:** the authors suggest trying 2.0 and 0.1. It might reduce harshness.
9. **Small LoRA on cross-attention, layers 2-6:** aimed at words. One song trained in 9.8 GB.
10. **Retake variation:** close cousins of a take you like. Now meaningful, because takes repeat.

Also cheap: a real stereo guide (ours is mono), and carving depths of 6 and 15 dB.

## What I could not determine
- What tempo, key, time signature and chunk mask do in covers.
- Whether K=3 sounds better than K=2: the blind listening set has no recorded result.
- Whether a voice reference changes the voice by ear. It was only scored on melody, words and voice-distance numbers.
- "Never tried" means I found no trace in saved workflows, scripts, docs or the backlog. Unsaved manual runs would not show.
- Composer constants are summarised as groups, as you asked. Some never reach a cover in flat-tempo builds.
