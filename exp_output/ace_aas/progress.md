# ACE-Step 1.5 AAS lyric-coverage node: progress log

Append-only. Times are local (2026-12-20).

- Read `report-ace-step.md`, upstream `lyric_alignment_common.py`, `lyric_score.py`, `lyric_timestamp.py`, `dit_score.py`, `dit_alignment.py`, `_dtw.py`, turbo `modeling_acestep_v15_turbo.py` attention/decoder; ComfyUI `ace_step15.py`, `ace15.py`, `model_base.py:2678-2719`.
- Weights: only `checkpoints/ace_step_1.5_turbo_aio.safetensors` (Comfy-Org/ACE-Step-1.5 @ 371bb168). No base DiT needed: upstream scores with whatever DiT generated (turbo by default), and neither the turbo nor the base upstream `config.json` carries `lyric_alignment_layers_config`, so both use the built-in heads `{2:[6],3:[10,11],4:[3],5:[8,9],6:[8]}`. HF pages archived in `docs/research/sources/2026-12-20-ace-aas/`.
- Downloaded turbo AIO (10 025 478 736 B), sha256 67b0f43a…1252bc matches HF LFS oid. Port check `scripts/test_port_equivalence.py`: scorer and timestamp aligner bit-identical to upstream on 20 random tensors.
- Capture probe (`scripts/probe_capture.py`, `logs/probe_capture.json`): rebuilt cross-attn output from the node's probabilities matches stock ComfyUI output at layers 2-6 to 0.13-0.33 % rel. error (bf16 vs fp32); wrong GQA mapping gives 95-1900 % (negative control). Rows sum to 1.
- Local ComfyUI started as transient user unit `ace-aas-comfy` (systemd-run --user --unit, MemoryMax=32G, --cache-none, port 8199, output dir exp_output/ace_aas/audio). Smoke test full_en_s101: success, 21 s whole workflow; AAS forward 0.087 s, scoring 1.1 s, extra VRAM 0.31 GB; dit_score 0.163.
- Generated 32 songs (full/umka x en/ru x seeds 101-108), 7-8 s each warm. Extending to seeds 109-116 (cheap) for more statistical power; best-of-8 on 101-108 stays the pre-specified test.
- 64 songs generated (seeds 101-116). AAS per song: forward 0.05-0.06 s, scoring 0.05-0.26 s (first call 1.1 s: numba JIT), extra VRAM 0.31 GB. Waiting on the faster-whisper venv install (uv still downloading nvidia wheels).
- whisper-large-v3 @ 06f233fe downloaded via hf (model.safetensors sha256 a8e94b85…40fd95 = LFS oid). Using transformers in the ComfyUI venv (`transcribe_hf.py`) because the faster-whisper venv's nvidia wheels crawl from PyPI.
- Single-file Whisper check full_en_s101 (9 s, 4.5 GB peak): transcript segment starts line up with AAS line starts within ~0.5 s; the one partial line Whisper heard ('Sentinel keeps the watch' only) is the line with the lowest AAS mean_peak (0.44) and coverage 0.6. Full transcription of 64 songs started.
- 64 Whisper-large-v3 transcripts (2-4 s each). `analyze.py` -> `results/{lines,songs}.csv`, `results/summary.large-v3.json`.
  Per line (832 lines, 205 Whisper-missed at recall < 0.5): AUROC coverage 0.91, mean_peak 0.92; pre-registered rule
  coverage < 0.5: precision 0.99, recall 0.49. Song level Spearman dit_score vs Whisper recall 0.78-0.85 per group (n=16),
  pooled 0.82. Best-of-8 by dit_score: Whisper rank 2/3/1/2 of 8 (random 4.5). lm_score (t=1 pure-noise row) weaker.
- Running determinism + noise-seed probe (`probe_noise_seed.py`).
- Determinism: seed-42 rescoring reproduced every dit_score exactly; noise-seed SD 0.002 vs between-seed SD 0.025-0.038. ComfyUI unit stopped; unused faster-whisper venv install killed and its dir removed. report.md written. Next: code review of the node.
- Code review (subagent, `review-node.md`) found a HIGH bug: the batch-2 scoring pass gave the lm row two timbre tokens
  and the dit row two zero keys (ComfyUI `refer_audio_order_mask=zeros(B)`). Fixed in node v2: two batch-1 passes,
  plus a guard asserting enc_len = lyrics + 1 + caption, plus a raise on header mismatch. v1 results moved to
  `superseded_v1_batch2/`. Re-running generation + scoring + analysis.
- v2 batch: 64 songs regenerated; decoded PCM is bit-identical to v1 audio for all 64, so the v1 Whisper transcripts are reused and the duplicate audio_v2/ was deleted.
- v2 analysis done (results/summary.large-v3.json, logs/analyze_v2.out); report.md updated to v2 numbers; ComfyUI unit stopped. Port test re-run on v2: OK.
