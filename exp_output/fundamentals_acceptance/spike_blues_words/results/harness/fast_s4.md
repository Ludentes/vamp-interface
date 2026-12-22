# fast_s4

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.554 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.363 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.22 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.85 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.8 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.17 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.01 | pass (<= 76.0) | provisional |
| room | decay_ms | 159.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 109.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.93 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.64 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 5: по залам с флешкой бегу ноги гудят (skipped, 0.286)
Clicks at: 48.63, 76.97, 82.56 s
Intro 2.65 s, outro 7.7 s, longest vocal gap 0.85 s.
