# cov_ru_k3_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k3_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.891 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.458 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.05 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.41 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.21 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.02 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 57.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 44.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.35 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.32 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 9: вот гид ведет за залом зал (garbled, 0.667); 16: умка светит для тебя (garbled, 0.5)
Clicks at: 68.84, 74.45, 82.86, 98.35, 99.34 s
Intro 2.21 s, outro 7.85 s, longest vocal gap 0.41 s.
