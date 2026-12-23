# b1d_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.867 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.526 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 62.1 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.36 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.85 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.64 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.16 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 79.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.15 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.91 | pass (<= 8.0) | provisional |
| artifacts | clicks | 20 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 1.95, 11.52, 16.30, 20.21, 22.82, 26.04, 31.95, 32.38, 35.84, 37.82, 42.82, 43.69, 54.12, 54.77, 60.59, 61.95, 63.90, 74.99, 75.65, 77.56 s
Intro 2.64 s, outro 9.83 s, longest vocal gap 3.36 s.
