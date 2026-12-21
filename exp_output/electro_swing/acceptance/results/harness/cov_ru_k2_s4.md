# cov_ru_k2_s4

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_ru_k2_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.909 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.471 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.03 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.47 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.21 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.96 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 47.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 69.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.12 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.54 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 98.84 s
Intro 2.21 s, outro 7.86 s, longest vocal gap 0.47 s.
