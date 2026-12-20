# ACE-Step 1.5 lyric-coverage score (AAS) as our own ComfyUI node: build and validation

Model direction 1 in `docs/research/2026-12-20-music-studio-pipeline-design-v2.md` (*Todo*). Run on this PC
(RTX 5090, 32 GB) on 2026-12-20. Progress log: `progress.md`. Everything here is reproducible with
`scripts/reproduce.sh`.

## Verdict

**Adopt AAS (`dit_score`) for best-of-N seed selection.** It costs about 0.07 s of DiT forward (two batch-1
passes) plus 0.1–0.25 s of CPU scoring and 0.15 GB of extra VRAM per candidate, and it agrees well with an
independent Whisper check. All numbers are from node v2, after the review fix described in *Review and fix*:

- **Song level:** Spearman ρ between `dit_score` and Whisper word recall across 16 seeds is 0.85 (full EN), 0.83
  (full RU), 0.86 (umka EN), 0.70 (umka RU); pooled over all 64 songs 0.75 (pooling mixes lyric sets with
  different score levels).
- **Best-of-8 (seeds 101–108, the pre-specified test):** the top-AAS seed is Whisper's rank 2, 3, 1 and 2 of 8 in
  the four groups (a random pick averages 4.5). Mean Whisper recall of the pick vs the group mean: 0.92 vs 0.84,
  0.75 vs 0.62, 0.77 vs 0.49, 0.90 vs 0.75.
- **Per line, as a "skipped line" flag:** AUROC 0.91 (line coverage) and 0.93 (line mean peak energy) for Whisper's
  "missed" label. The pre-registered rule "line coverage < 0.5" is almost never wrong (precision 0.99, 105 of 106
  flags) but catches only half the missed lines (recall 0.51). A mean-peak threshold near 0.46 reaches
  precision 0.88 / recall 0.76, but that threshold was picked in-sample.

Use `dit_score`, not `lm_score`: the pure-noise row (t = 1) is much weaker (ρ 0.15–0.69).

## Setup

- **Weights.** Only `ace_step_1.5_turbo_aio.safetensors` was needed. It comes from Comfy-Org/ACE-Step-1.5 at
  revision `371bb1680f8c88d8c1083f6ffb6330d3d55bff76`, is 10 025 478 736 bytes, and its sha256 `67b0f43a…1252bc`
  equals the HF LFS oid (`logs/sha256_turbo_aio.txt`). It is in
  `/home/newub/w/ComfyUI/models/checkpoints/`.
  - **No base DiT.** Upstream scores with whatever DiT generated the song (turbo by default). The turbo and base
    `config.json` on HF both lack `lyric_alignment_layers_config`, so both use the built-in heads. Archived in
    `docs/research/sources/2026-12-20-ace-aas/`.
- **Whisper.** `openai/whisper-large-v3` at `06f233fe06e710322aca913c1bc4249a0d71fce1`; its `model.safetensors`
  sha256 `a8e94b85…40fd95` equals the LFS oid. It is in the HF cache and runs through transformers 5.8.1 in the
  ComfyUI venv, in fp16 on the GPU.
  - Faster-whisper (`scripts/transcribe.py`) was the first plan. Its CUDA wheels came from PyPI at about 1 MB/s,
    so it was abandoned; its unfinished venv was deleted.
- **ComfyUI.** Local install at `eee59185f`: torch 2.12.0+cu130, Python 3.12.4, numba 0.65.1.
  - It ran as the transient user unit `ace-aas-comfy`: `systemd-run --user --unit … -p MemoryMax=32G`, with
    `--cache-none`, port 8199 and output dir `exp_output/ace_aas/audio`. This is a unit rather than `--scope`, so it
    could be stopped by name; the memory cap is the same. It was stopped at the end.
  - Every other GPU-touching probe ran under `systemd-run --user --scope -p MemoryMax=32G`. Nothing else was
    using the GPU (about 1 GB of desktop processes).
- **Upstream reference.** ACE-Step-1.5 at `2e59c9d00d62c86ddb3d3b779203a20663f001f7`, from the local pinned clone.

## The node

- **Files.** The live copy is `/home/newub/w/ComfyUI/custom_nodes/ace_lyric_coverage/__init__.py`. The repo copy
  is `comfyui/custom_nodes/ace_lyric_coverage/__init__.py`, identical.
- **Node.** `AceStepLyricCoverage`, shown as "ACE-Step 1.5 Lyric Coverage (AAS)".
- **Inputs.** MODEL, CLIP, positive CONDITIONING, the sampled LATENT, and the same lyrics string and language that
  went into `TextEncodeAceStepAudio1.5`. Also `inference_steps` (8), `noise_seed` (42, the upstream default) and an
  optional `save_path`, which writes the JSON plus an `_mats.npz` with the energy matrices and the selected heads.
- **Outputs.** A `report_json` STRING and a `dit_score` FLOAT. It is an output node, so the JSON also appears in
  the UI and in `/history`.

What it does, with upstream file:line in the code comments:

1. **Builds the two upstream rows** (each run as its own batch-1 pass; see *Review and fix*) from the final latent x0 and seeded noise n (`lyric_score.py:70-81`):
   - "lm": x = n at t = 1;
   - "dit": x = t·n + (1−t)·x0 at t = 1/steps.
2. **Runs one DiT forward** through ComfyUI's own `extra_conds` and `apply_model`, so the LM audio codes, the
   silence timbre and the lyric embeddings are exactly what the KSampler saw.
3. **Captures the cross-attention softmax** of heads `{2:[6], 3:[10,11], 4:[3], 5:[8,9], 6:[8]}`
   (`lyric_alignment_common.py:12`) by swapping the `forward` of those five `cross_attn` modules, then stops after
   layer 6.
4. **Slices the lyric rows**: after the `# Languages\n{lang}\n\n# Lyric\n` header and before the first
   `<|endoftext|>` (`lyric_alignment_common.py:85-106`). The token ids come from `clip.tokenize`, so they are the
   ones ComfyUI embedded. The header boundary matched in all 64 songs.
5. **Scores** with a line-for-line port of `MusicLyricScorer` (`dit_score.py`): min-max energy, DTW on energy²,
   coverage, monotonicity, path confidence, and `cov² · mono² · conf`.
6. **Timestamps lines** with a port of `MusicStampsAligner` (`dit_alignment.py`): bidirectional consensus,
   violence 2.0, DTW.
7. **Adds our per-line fields** (not upstream). Lines are split at "\n" tokens as upstream does. Each line gets:
   - `coverage`: the share of word tokens whose row-max energy is above 0.1;
   - `mean_peak`: the mean row-max energy;
   - `path_conf`;
   - `path_frames`;
   - `consensus_peak`;
   - `start_s` / `end_s`.

### Deviations from upstream

- **Attention probabilities are fp32** (softmax of q·kᵀ/√d from the bf16 projections). Upstream's eager path
  takes the softmax in fp32 and casts it back to the query dtype.
  - Check: rebuilding the stock output from our probabilities gives 0.13–0.33 % relative error at layers 2–6.
  - Negative control: the wrong GQA mapping gives 95–1900 % (`logs/probe_capture.json`).
- **Early exit is real.** Upstream computes `max_needed_layer` but never breaks out of the loop
  (`modeling_acestep_v15_turbo.py:1458-1490`). We raise after layer 6. Attentions of layers ≤ 6 do not depend on
  later layers.
- **The noise realisation differs from upstream for the same seed.** Our noise is laid out [1, 64, T] on the CUDA
  generator; upstream's is [B, T, 64]. Score spread across noise seeds is SD 0.002, against a between-seed spread
  of 0.036–0.040 (`logs/probe_noise_seed.json`, v2). Re-running with seed 42 reproduced every score exactly.
- **The model scored is ComfyUI's ACE-Step 1.5.** It differs from upstream: the lyric encoder has no sliding
  window, and the LM CFG is legacy (see `report-ace-step.md`). AAS measures the model we actually run.
- **Per-line fields, timing and VRAM in the JSON are ours.**

## Review and fix

A code review by a subagent (`review-node.md`) found a **HIGH** bug in node v1, which scored both rows in one
batch-2 forward.

- **Cause.** ComfyUI's forward sets `refer_audio_order_mask = zeros(B)` (`ace_step15.py:1129-1130`).
  `unpack_timbre_embeddings` (`ace_step15.py:453-482`) therefore gave the lm row two timbre tokens and the dit row
  two zero keys. Upstream gives each row one timbre token (`lyric_score.py:83`).
- **Fix (v2).** Two batch-1 passes. A guard now asserts `enc_len == lyric tokens + 1 + caption`, which is the
  regression test for this class of bug, and a header-boundary mismatch now raises.
- **Effect.** v1's dit_score was systematically different (full_en_s101: 0.163 in v1, 0.188 in v2). v1's
  agreement numbers were similar: ρ 0.78–0.85, per-line AUROC 0.91/0.92, the same best-of-8 picks. v1 outputs are
  kept in `superseded_v1_batch2/`.
- **Audio unchanged.** The v2 regeneration is PCM-bit-identical to v1 for all 64 songs, so the Whisper transcripts
  carry over.
- **Side note for the pipeline.** Stock ComfyUI generation has the same quirk whenever CFG batches cond and uncond
  at B = 2. Turbo at cfg 1 is unaffected; base/SFT with CFG would be affected.
- **Still open (MEDIUM).** The node checks that the lyrics input matches the conditioning only by token count.

**Port check.** `scripts/test_port_equivalence.py` imports the pinned upstream `dit_score.py` and
`dit_alignment.py`, from the clone and not copied into the repo. On 20 random attention tensors our score and
token timestamps are bit-identical to upstream's: max |Δ| = 0.0.

## Validation design

- **Generation.** Settings are the shard run's (`scripts/music_pipeline_shard/build_workflow.py`):
  - turbo AIO, its STYLE tags, 66 bpm, Eb major, 4/4, 120 s;
  - LM cfg 2.0 / T 0.85 / top-p 0.9;
  - shift 3, 8 euler steps, cfg 1.0;
  - the same seed for TextEncode and KSampler.
- **Lyric sets.**
  - `umka`: `data/song_spec/lyrics/umka.{en,ru}.txt` (verse + chorus, 8 lines), with `+` and `-` stripped the way
    `yue2_draft.py` does it.
  - `full`: the shard run's full song (18 sung lines), where the LM is known to drop lines.
  - Both sets were run in both languages, with seeds 101–116, for 64 songs. Lyrics as sent are in
    `scripts/workflows/lyrics_*.txt`, and each API workflow is in `scripts/workflows/*.api.json`.
- **Whisper reference.** No lyric prompt is given; it is independent of AAS. Settings:
  - large-v3 on the full mix (no vocal separation on this PC);
  - language fixed, beam 5, sequential long-form decoding, `condition_on_prev_tokens=False`.
- **Matching transcripts to lines.** A monotonic DP aligns lyric words to transcript words, with a fuzzy word match
  (difflib ratio ≥ 0.6) and free gaps. Per line we get word recall and WER against the matched span. "Missed"
  means recall < 0.5; 0.34 and 0.67 are reported too.
- **Pre-registered tests.** The AAS "missed" rule is line coverage < 0.5. The best-of-N test is best-of-8 on seeds
  101–108. Seeds 109–116 were added afterwards for power, and best-of-16 is reported as well.

## Results

All numbers are in `results/summary.large-v3.json`, with per line and per song in `results/lines.csv` and
`results/songs.csv`.

### Per line: AUROC for Whisper "missed" (recall < 0.5)

| Group | Lines | Missed | coverage | mean_peak | path_conf | consensus_peak | Rule cov < 0.5: P / R |
|---|---|---|---|---|---|---|---|
| all | 832 | 205 | 0.91 | 0.93 | 0.75 | 0.84 | 0.99 / 0.51 |
| full EN | 288 | 36 | 0.96 | 0.99 | 0.88 | 0.92 | 0.95 / 0.58 |
| full RU | 288 | 91 | 0.86 | 0.84 | 0.76 | 0.79 | 1.00 / 0.43 |
| umka EN | 128 | 59 | 0.95 | 0.98 | 0.61 | 0.98 | 1.00 / 0.56 |
| umka RU | 128 | 19 | 0.86 | 0.91 | 0.61 | 0.93 | 1.00 / 0.63 |

- **The results are stable under the threshold for "missed".** At 0.34 and 0.67, AUROC for coverage is 0.90 and
  0.89, and for mean_peak 0.92 and 0.90.
- **Timing.** On lines Whisper heard, the AAS line start falls within 1 s of the start of the Whisper segment
  holding the line's first word for 61 % of lines, and within 3 s for 85 % (median 0.56 s). This is coarse
  because the comparison is at segment level.

### Song level, 16 seeds per group

| Group | ρ(dit_score, W-recall) | ρ(dit_score, −WER) | ρ(lm_score, W-recall) | ρ(dit coverage, W-recall) | ρ(line_cov_mean, W-recall) |
|---|---|---|---|---|---|
| full EN | 0.85 | 0.86 | 0.32 | 0.88 | 0.89 |
| full RU | 0.83 | 0.84 | 0.69 | 0.86 | 0.87 |
| umka EN | 0.86 | 0.84 | 0.15 | 0.92 | 0.88 |
| umka RU | 0.70 | 0.64 | 0.62 | 0.72 | 0.70 |

Pooled over 64 songs: ρ(dit_score, W-recall) = 0.75.

### Best-of-N by dit_score

W-recall is Whisper word recall. A rank of 1 means Whisper's best seed in the group.

| Group | Best-of-8: pick (W-recall, rank) | Group mean / max | Best-of-16: pick (W-recall, rank) | Group mean / max |
|---|---|---|---|---|
| full EN | s101 (0.92, 2/8) | 0.84 / 0.93 | s109 (0.97, 1/16) | 0.85 / 0.97 |
| full RU | s102 (0.75, 3/8) | 0.62 / 0.80 | s102 (0.75, 6/16) | 0.65 / 0.84 |
| umka EN | s106 (0.77, 1/8) | 0.49 / 0.77 | s115 (0.83, 1/16) | 0.52 / 0.83 |
| umka RU | s106 (0.90, 2/8) | 0.75 / 0.91 | s115 (0.88, 5/16) | 0.74 / 0.94 |

A random pick has an expected rank of 4.5 of 8, or 8.5 of 16. The pick always beats the group mean and never
picks a bad seed. The one complete failure in the set, umka EN s109 (Whisper recall 0.03, almost no vocals), has
the lowest dit_score in its group.

### Runtime and VRAM, RTX 5090, bf16

| Item | Value |
|---|---|
| AAS DiT forward, 2 batch-1 passes, early exit at layer 6 | 0.073 s median |
| AAS total, including DTW and the per-line breakdown | 0.30 s median, 1.3 s first call (numba JIT) |
| Extra VRAM over the loaded model | 0.15 GB (peak allocated in the node 0.62 GB) |
| Whole generation (LM + 8 steps + decode + save + AAS), warm | 7–8 s per 120 s song |
| Whisper large-v3 per song (reference only) | 2.7 s median, 4.5 GB |

## Caveats

- **The Whisper labels are noisy.** Whisper heard the full mix, with no separation. Rare words and names (Chopin,
  Dasha, Sentinel, «алерты», «экспонаты») produce false "missed" lines, mostly in Russian. This caps the agreement
  we can measure, and it is likely why full RU is the weakest group. The near-perfect precision of the coverage
  rule suggests that a line AAS flags really is missing.
- **Per-line coverage saturates.** The DTW gives every line some frames, so `coverage` is 1.0 for most sung lines.
  `mean_peak` ranks lines better, but its threshold (about 0.45–0.55 depending on the group) was fit in-sample. It
  needs a held-out check before it becomes a hard rule.
- **One song style (piano ballad) and one model (turbo AIO).** The default heads were picked upstream for the 2B
  DiT; for the XL models they must come from the config.
- **Seed selection** here varies the LM seed and the DiT seed together, as in our workflow. AAS cannot fix a plan
  that drops lines; it only finds the seeds whose plan kept them.

## Next steps

1. **Wire AAS into the music driver as a best-of-N reranker.** Generate N = 8 seeds, keep the top `dit_score`, and
   log the per-line JSON with each candidate. Cost is about 8 × 7 s on the 5090.
2. **Flag skipped lines** with `coverage < 0.5`: almost no false alarms. For more recall, validate a `mean_peak`
   threshold on a held-out batch, ideally against Whisper on separated vocals (Mel-Band RoFormer).
3. **Optionally average `dit_score` over 2–3 noise seeds.** That costs 0.05 s each, and the noise SD is 0.002.
4. **Later:** use AAS plus Whisper as the reward for the DiT reward LoRA (direction 4 in `report-ace-step.md`), and
   try AAS for choosing the duration or LM-CFG fix.

## Files written

**Repo**, none committed:
- `comfyui/custom_nodes/ace_lyric_coverage/__init__.py`: the node.
- `exp_output/ace_aas/`:
  - `.gitignore`: audio, weights and npz;
  - `progress.md`, this `report.md` and `review-node.md` (the code review, with the action taken on each finding);
  - `superseded_v1_batch2/`: v1 `aas/`, `results/`, the generation log and the noise probe, with a README;
  - `scripts/`:
    - `reproduce.sh`;
    - `run_generation.py`, `probe_capture.py`, `probe_noise_seed.py`, `test_port_equivalence.py`;
    - `transcribe_hf.py`, which was used;
    - `transcribe.py`, the faster-whisper alternative, not used;
    - `analyze.py`;
    - `workflows/`: 64 API workflow JSONs and 4 lyric texts;
  - `aas/*.json`: 64 node reports. The `aas/*_mats.npz` matrix files are git-ignored, 376 MB;
  - `whisper/*.large-v3.json`: 64 transcripts;
  - `results/`: `lines.csv`, `songs.csv`, `summary.large-v3.json`;
  - `logs/`: the download logs, `sha256_turbo_aio.txt`, `hf_tree_Comfy-Org_ACE-Step-1.5.json`,
    `probe_capture.json`, `probe_noise_seed.json`, `generation.jsonl`, `run_generation*.out`,
    `transcribe_hf.out` and `analyze_v2.out`;
  - `audio/songs/*.flac`: 64 songs, git-ignored, 570 MB.
- `docs/research/sources/2026-12-20-ace-aas/`: six archived HF pages (raw and text are git-ignored, cards and
  `fetch-log.jsonl` are tracked).

**Outside the repo:**
- `/home/newub/w/ComfyUI/custom_nodes/ace_lyric_coverage/__init__.py`: the live node.
- `/home/newub/w/ComfyUI/models/checkpoints/ace_step_1.5_turbo_aio.safetensors`: 9.3 GB.
- `~/.cache/huggingface/hub/models--openai--whisper-large-v3/`: 3.1 GB plus the tokenizer and config files.
