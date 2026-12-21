# spike3b_scoreswing15_en_s4

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/spike3b_scoreswing15_en_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.949 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.386 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.75 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.68 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.26 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 64.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.72 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.68 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 6.36, 11.56, 43.73, 73.73, 99.34 s
Intro 2.68 s, outro 7.85 s, longest vocal gap 0.0 s.
