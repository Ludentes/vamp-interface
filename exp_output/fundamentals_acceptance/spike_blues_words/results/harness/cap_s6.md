# cap_s6

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/cap_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.554 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.563 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 134.68 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.18 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 11.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 4.0 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.97 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 72.91 | pass (<= 76.0) | provisional |
| room | decay_ms | 119.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 159.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.67 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.59 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, trailing_silence, start_level
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.143); 2: пять пультов на столе а толку нет (skipped, 0.286); 4: по залам с флешкой бегу ноги гудят (garbled, 0.429); 5: по залам с флешкой бегу ноги гудят (garbled, 0.571); 6: нажал и на киоски ролики летят (garbled, 0.667)
Clicks at: 40.49, 138.53 s
Intro 4.0 s, outro 11.6 s, longest vocal gap 1.18 s.
