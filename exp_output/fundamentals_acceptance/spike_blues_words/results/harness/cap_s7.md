# cap_s7

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/cap_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.607 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.523 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 131.08 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.34 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 11.55 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 4.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.78 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.0 | pass (<= 76.0) | provisional |
| room | decay_ms | 157.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 174.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.33 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.31 | pass (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.286); 2: пять пультов на столе а толку нет (skipped, 0.143); 6: нажал и на киоски ролики летят (garbled, 0.667)
Clicks at: 3.99, 40.49, 46.89, 88.49, 115.93, 123.90 s
Intro 4.01 s, outro 11.51 s, longest vocal gap 1.34 s.
