# cap_s3

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/cap_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.5 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.452 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 133.69 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.24 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 11.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.97 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.39 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.01 | pass (<= 76.0) | provisional |
| room | decay_ms | 134.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 134.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.99 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.76 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.286); 2: пять пультов на столе а толку нет (skipped, 0.286); 5: по залам с флешкой бегу ноги гудят (skipped, 0.286); 6: нажал и на киоски ролики летят (garbled, 0.5)
Clicks at: 139.94 s
Intro 3.97 s, outro 11.61 s, longest vocal gap 1.24 s.
