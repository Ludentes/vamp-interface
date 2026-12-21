# diagK3_straight_en_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/diagK3_straight_en_s3_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.943 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.48 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 1.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.18 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.11 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 64.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.17 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.9 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 15 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.667); 6: every hall the whole day through (garbled, 0.667)
Clicks at: 0.49, 0.98, 1.47, 8.32, 29.50, 37.37, 96.39, 96.88, 97.37, 97.87, 98.36, 98.85, 99.34, 99.83, 100.08 s
Intro 2.18 s, outro 5.9 s, longest vocal gap 0.0 s.
