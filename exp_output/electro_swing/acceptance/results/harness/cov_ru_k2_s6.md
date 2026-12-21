# cov_ru_k2_s6

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k2_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.873 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.32 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.53 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.44 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.85 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.22 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.34 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.13 | pass (<= 76.0) | provisional |
| room | decay_ms | 44.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 59.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.81 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.07 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 13: умка светит для тебя (garbled, 0.5); 16: умка светит для тебя (garbled, 0.5); 21: умка светит для тебя (garbled, 0.5)
Clicks at: 50.94, 97.37, 97.87, 98.35, 99.34 s
Intro 2.22 s, outro 7.89 s, longest vocal gap 0.44 s.
