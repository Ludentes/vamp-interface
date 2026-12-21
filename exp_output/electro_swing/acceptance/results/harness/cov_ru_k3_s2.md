# cov_ru_k3_s2

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.855 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.576 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 92.44 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.42 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.02 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.99 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 49.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 47.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.98 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.05 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 9: вот гид ведет за залом зал (garbled, 0.667); 13: умка светит для тебя (garbled, 0.5)
Clicks at: 31.47, 38.99, 41.30, 41.59, 55.03, 62.94, 72.78, 98.35, 99.34 s
Intro 2.02 s, outro 7.86 s, longest vocal gap 0.42 s.
