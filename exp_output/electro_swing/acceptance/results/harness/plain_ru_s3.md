# plain_ru_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/plain_ru_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.9 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.043 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 65.61 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.61 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 15.07 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.51 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 61.71 | pass (<= 76.0) | provisional |
| room | decay_ms | 124.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 159.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 4.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 0.75 | pass (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, first_vocal, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 24: умка светит для тебя (skipped, 0.0)
Clicks at: 18.77, 20.25, 30.08, 31.06, 37.93, 46.80, 59.08, 74.84, 97.95 s
Intro 15.07 s, outro -0.01 s, longest vocal gap 1.61 s.
