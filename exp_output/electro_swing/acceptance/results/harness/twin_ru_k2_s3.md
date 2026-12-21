# twin_ru_k2_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/twin_ru_k2_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.818 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 1 | **FAIL** (<= 0) | content |
| melody | dtw_kappa | 0.419 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 91.38 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.46 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.65 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.68 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.84 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 84.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 82.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.03 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.88 | pass (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, no_repeated_line, melody_shape, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 11: пусть даже связь оборвалась (skipped, 0.0); 12: рассказ как прежде не замрет (skipped, 0.2)
Repeated lines: 9 at 33.69 s
Clicks at: 2.41, 68.85, 72.78, 81.11, 97.86, 98.36 s
Intro 2.68 s, outro 7.84 s, longest vocal gap 0.46 s.
