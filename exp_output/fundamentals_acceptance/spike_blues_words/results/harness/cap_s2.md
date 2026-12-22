# cap_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/cap_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.571 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.591 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 128.58 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.33 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 11.5 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.97 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 72.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 139.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 84.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.34 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.68 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, trailing_silence, start_level
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.143); 2: пять пультов на столе а толку нет (skipped, 0.286); 4: по залам с флешкой бегу ноги гудят (garbled, 0.571); 9: а умка знает какой не отвечает (garbled, 0.667)
Clicks at: 19.63, 138.53 s
Intro 3.99 s, outro 11.49 s, longest vocal gap 1.33 s.
