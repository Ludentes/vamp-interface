# cov_blues_k3_s3

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_blues_k3_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.286 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 6 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.579 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 123.26 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.44 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.68 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 89.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 62.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.06 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 19 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.286); 2: пять пультов на столе а толку нет (skipped, 0.143); 3: свет климат киоски теперь один планшет (skipped, 0.333); 4: по залам с флешкой бегу ноги гудят (skipped, 0.143); 5: по залам с флешкой бегу ноги гудят (skipped, 0.143); 6: нажал и на киоски ролики летят (skipped, 0.167)
Clicks at: 11.90, 16.59, 19.67, 24.00, 27.83, 27.90, 32.00, 32.59, 40.57, 42.92, 48.00, 56.30, 80.00, 106.67, 112.00, 122.67, 132.00, 147.00, 149.00 s
Intro 3.99 s, outro 11.72 s, longest vocal gap 1.44 s.
