# cov_ru_k2_s1

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k2_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.855 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.307 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.22 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.57 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 99.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 99.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.94 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.73 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: умка светит для тебя (garbled, 0.5); 13: умка светит для тебя (garbled, 0.5); 16: умка светит для тебя (garbled, 0.5)
Clicks at: 0.97, 43.08 s
Intro 2.22 s, outro 7.82 s, longest vocal gap 0.0 s.
