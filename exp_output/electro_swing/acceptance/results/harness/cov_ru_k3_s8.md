# cov_ru_k3_s8

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k3_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.873 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.454 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 91.62 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.46 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.85 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.21 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.6 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 52.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 54.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.64 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: умка светит для тебя (garbled, 0.5); 13: умка светит для тебя (garbled, 0.5); 24: умка светит для тебя (garbled, 0.5)
Clicks at: 37.37, 40.32, 45.24, 48.89, 51.41, 72.78, 82.61, 94.42, 96.39, 97.37, 98.35, 99.34 s
Intro 2.21 s, outro 7.9 s, longest vocal gap 0.46 s.
