# cov_en_k3_s1

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_en_k3_s1_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.892 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.474 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.19 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.45 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.41 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.52 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 42.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.91 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.53 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 13 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: every hall the whole day through (garbled, 0.5); 16: umka keeps the light for you (garbled, 0.5)
Clicks at: 1.96, 4.91, 5.89, 8.32, 13.76, 43.73, 45.24, 68.84, 97.37, 98.35, 99.33, 99.83, 100.32 s
Intro 2.41 s, outro 7.86 s, longest vocal gap 0.45 s.
