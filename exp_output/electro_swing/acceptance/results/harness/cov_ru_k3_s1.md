# cov_ru_k3_s1

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k3_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.845 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.447 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.41 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.4 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.22 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.69 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.0 | pass (<= 76.0) | provisional |
| room | decay_ms | 54.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 84.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.85 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.37 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 15 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: умка светит для тебя (garbled, 0.5); 9: вот гид ведет за залом зал (garbled, 0.667); 13: умка светит для тебя (garbled, 0.5); 24: умка светит для тебя (garbled, 0.5)
Clicks at: 0.97, 5.89, 13.76, 19.66, 29.50, 37.37, 45.24, 45.99, 49.17, 62.94, 66.64, 92.45, 97.37, 99.33, 100.32 s
Intro 2.22 s, outro 7.86 s, longest vocal gap 0.4 s.
