# spike3b_scoreswing15_en_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/spike3b_scoreswing15_en_s3_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.937 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.368 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.78 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.6 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.68 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.82 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.01 | pass (<= 76.0) | provisional |
| room | decay_ms | 59.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 59.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.37 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.17 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.667); 14: every hall the whole day through (garbled, 0.5)
Clicks at: 11.56, 48.00, 97.87, 99.34, 100.32 s
Intro 2.68 s, outro 7.82 s, longest vocal gap 0.0 s.
