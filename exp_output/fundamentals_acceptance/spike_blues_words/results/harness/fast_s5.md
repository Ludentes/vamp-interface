# fast_s5

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.732 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.354 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 90.03 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.99 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.95 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.7 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.64 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.69 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 72.92 | pass (<= 76.0) | provisional |
| room | decay_ms | 84.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 67.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.56 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.38 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (garbled, 0.571); 2: пять пультов на столе а толку нет (garbled, 0.429)
Clicks at: 67.03, 71.77, 82.42 s
Intro 2.64 s, outro 7.7 s, longest vocal gap 0.99 s.
