# fast_s8

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.768 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.178 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.1 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.01 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.8 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.64 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.44 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.03 | pass (<= 76.0) | provisional |
| room | decay_ms | 107.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 189.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.5 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.06 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 67.02, 82.42, 92.33 s
Intro 2.64 s, outro 7.75 s, longest vocal gap 1.01 s.
