# cov_en_k3_s6

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_en_k3_s6_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.905 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.481 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.12 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.28 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.85 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.98 | pass (<= 76.0) | provisional |
| room | decay_ms | 79.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 79.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.24 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.72 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 16 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 0.48, 0.52, 1.96, 5.89, 10.58, 13.76, 36.11, 37.37, 45.24, 68.84, 76.71, 92.45, 96.39, 97.37, 98.35, 99.34 s
Intro 2.28 s, outro 7.88 s, longest vocal gap 0.0 s.
