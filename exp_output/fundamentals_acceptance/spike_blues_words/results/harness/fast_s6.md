# fast_s6

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.607 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.377 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.69 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.35 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 72.95 | pass (<= 76.0) | provisional |
| room | decay_ms | 87.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 119.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.4 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.04 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (garbled, 0.571); 2: пять пультов на столе а толку нет (garbled, 0.571)
Clicks at: 3.97, 29.95, 53.72, 92.39 s
Intro 2.65 s, outro 7.67 s, longest vocal gap 0.56 s.
