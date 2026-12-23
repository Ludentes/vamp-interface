# b3ph_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3ph_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.912 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.457 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 62.47 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.51 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.81 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.0 | pass (<= 76.0) | provisional |
| room | decay_ms | 107.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 124.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.34 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.77 | pass (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: завис киоск и где искать никто не подсказал (garbled, 0.625)
Clicks at: 24.66, 27.39, 52.82, 61.05, 61.95, 79.78, 81.49, 88.58 s
Intro 2.99 s, outro 7.85 s, longest vocal gap 3.51 s.
