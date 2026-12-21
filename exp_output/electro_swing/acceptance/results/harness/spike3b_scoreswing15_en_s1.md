# spike3b_scoreswing15_en_s1

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/spike3b_scoreswing15_en_s1_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.905 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.374 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 93.02 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.64 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.65 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.4 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.29 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.1 | pass (<= 76.0) | provisional |
| room | decay_ms | 77.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 77.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.54 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.09 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 14: every hall the whole day through (garbled, 0.5); 24: umka keeps a light for you (garbled, 0.667)
Clicks at: 0.97, 1.96, 3.24, 5.89, 38.13 s
Intro 2.4 s, outro 7.86 s, longest vocal gap 0.64 s.
