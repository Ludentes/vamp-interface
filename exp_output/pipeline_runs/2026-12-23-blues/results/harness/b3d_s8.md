# b3d_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3d_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.85 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.426 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 62.4 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.65 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.7 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.6 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.35 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 139.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 139.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.59 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.03 | pass (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 7: завис киоск а где завис никто не подсказал (garbled, 0.5)
Clicks at: 22.83, 25.39, 43.04, 43.69, 54.78, 67.58, 70.43, 75.65 s
Intro 2.6 s, outro 7.94 s, longest vocal gap 3.65 s.
