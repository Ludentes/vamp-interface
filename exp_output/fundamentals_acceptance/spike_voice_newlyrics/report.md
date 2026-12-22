# Spike: voice-only jazz with the stress-fixed lyrics (2026-12-22)

Answer: **(a) still about 0.82.** V1 median recall 0.806 vs A1 0.818 (diff -0.012; per-seed diffs -0.023, +0.091, 0, -0.023, +0.023, 0, +0.023, 0; median per-seed diff 0.0).
The lyric change («Пропа́ла» in data/song_spec, vs «Пропала́» in the scratch copy) does not explain the 0.65-0.72 of the later arms; the band plateau is real.

Tables: `results/table.md` (`scripts/aggregate.py`). Medians V1 (A1): recall 0.806 (0.818), Whisper 0.829 (0.818), skipped 0 (0), kappa 0.722 (0.712), aas 0.893 (0.888); V1 mix swing 1.095 (A1 1.084).
Per-seed recall A1: .818 .682 .818 .841 .818 .818 .75 .705. V1: .795 .773 .818 .818 .841 .818 .773 .705.

Method: A1 guide (`spike_jazz_words/guides/..._acc-none_full*`), `scripts/run_v1.sh` (copy of spike_carve_bass driver; caption jazz_swing, K=3, cs 1.0, acute, seeds 1-8), lyrics `data/song_spec/lyrics/umka_jazz.ru.txt`;
scored with the same lyrics file and A1's score_sung.mid. ComfyUI 8244 pid 3268404 stopped.
Concerns: the harness reads the new lyrics for V1 but A1 was scored against the scratch copy (one word differs by stress mark only). Brief says guide acc texture; A1's guide is acc-none, A1's was used as instructed.
First harness attempt on CPU was ~6 min/take; stopped and rerun with GPU visible (take 1 reused from the cache of the CPU run). Guides not re-scored.
