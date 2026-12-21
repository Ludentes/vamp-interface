# spike1_plain_en_s3

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/spike1_plain_en_s3_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.361 | **FAIL** (>= 0.7) | gate |
| completeness | skipped_lines | 15 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 1 | **FAIL** (<= 0) | content |
| melody | dtw_kappa | 0.081 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 30.62 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 15.16 | **FAIL** (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 16.7 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 8.62 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.12 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 61.85 | pass (<= 76.0) | provisional |
| room | decay_ms | 97.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 119.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.74 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 0.37 | pass (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_en, no_skipped_line, no_repeated_line, melody_shape, longest_vocal_gap, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (skipped, 0.0); 2: and pause before a darkened frame (skipped, 0.0); 5: umka keeps the light for you (skipped, 0.167); 6: every hall the whole day through (skipped, 0.0); 7: one soft touch and rooms awake (skipped, 0.167); 9: a guide walks in a tablet glows (garbled, 0.571); 10: so step by step the story turns (garbled, 0.571); 13: umka keeps the light for you (skipped, 0.0); 14: every hall the whole day through (skipped, 0.0); 15: one soft touch and rooms awake (skipped, 0.0); 16: umka keeps the light for you (skipped, 0.0); 19: then new pictures arrive while you sleep (skipped, 0.0); 20: and by dawn a new show will appear (skipped, 0.0); 21: umka keeps the light for you (skipped, 0.0); 22: every hall the whole day through (skipped, 0.0); 23: one soft touch and rooms awake (skipped, 0.0); 24: umka keeps a light for you (skipped, 0.0)
Repeated lines: 3 at 16.03 s
Clicks at: 0.33, 2.77, 4.72, 4.74, 5.21, 20.10, 27.89, 50.34, 57.17, 80.33 s
Intro 8.62 s, outro 25.36 s, longest vocal gap 15.16 s.
