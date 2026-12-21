# cov_en_k2_s5

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_en_k2_s5_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.867 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.315 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.67 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.4 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.63 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.09 | pass (<= 76.0) | provisional |
| room | decay_ms | 162.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 44.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.85 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.63 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 9: a guide walks in a tablet glows (garbled, 0.429); 24: umka keeps a light for you (garbled, 0.667)
Clicks at: 0.50, 0.52, 1.48, 1.50, 11.57, 37.37, 41.30, 97.37 s
Intro 2.4 s, outro 7.86 s, longest vocal gap 0.67 s.
