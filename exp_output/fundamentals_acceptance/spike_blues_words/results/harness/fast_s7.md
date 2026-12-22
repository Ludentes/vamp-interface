# fast_s7

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.786 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.339 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 91.62 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.92 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.95 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.63 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.32 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 72.92 | pass (<= 76.0) | provisional |
| room | decay_ms | 89.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.36 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.05 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (garbled, 0.429); 6: нажал и на киоски ролики летят (garbled, 0.667)
Clicks at: 20.46, 29.96, 32.28, 35.00, 67.02, 82.56, 89.90 s
Intro 2.63 s, outro 7.68 s, longest vocal gap 0.92 s.
