# cov_en_k3_s4

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_en_k3_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.873 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.503 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 93.73 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.7 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.53 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.01 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 69.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.53 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.21 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: every hall the whole day through (garbled, 0.5); 9: a guide walks in a tablet glows (garbled, 0.571); 22: every hall the whole day through (garbled, 0.5)
Clicks at: 4.59, 13.76, 37.37, 43.73, 97.37, 98.35, 99.34 s
Intro 2.7 s, outro 7.85 s, longest vocal gap 0.0 s.
