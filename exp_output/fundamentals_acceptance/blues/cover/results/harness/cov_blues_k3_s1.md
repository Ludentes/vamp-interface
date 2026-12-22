# cov_blues_k3_s1

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_blues_k3_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.304 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.619 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 125.53 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.46 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.6 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.7 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 134.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 144.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.27 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.54 | pass (<= 8.0) | provisional |
| artifacts | clicks | 16 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.143); 2: пять пультов на столе а толку нет (skipped, 0.0); 3: свет климат киоски теперь один планшет (skipped, 0.167); 4: по залам с флешкой бегу ноги гудят (garbled, 0.571); 5: по залам с флешкой бегу ноги гудят (garbled, 0.429); 6: нажал и на киоски ролики летят (garbled, 0.5)
Clicks at: 3.67, 32.00, 40.62, 43.00, 48.00, 63.00, 64.00, 80.00, 91.00, 100.00, 106.67, 116.00, 122.67, 132.00, 138.62, 152.00 s
Intro 4.01 s, outro 11.67 s, longest vocal gap 1.46 s.
