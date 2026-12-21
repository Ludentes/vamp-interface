# plain_ru_s2

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/plain_ru_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.6 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 8 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | -0.094 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 47.73 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 12.23 | **FAIL** (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 1.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 0.0 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.54 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 68.95 | pass (<= 76.0) | provisional |
| room | decay_ms | 124.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 109.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.91 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 1.82 | pass (<= 8.0) | provisional |
| artifacts | clicks | 22 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, longest_vocal_gap, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: в каждом зале каждый день (skipped, 0.0); 7: лишь коснись проснется зал (skipped, 0.0); 8: умка светит для тебя (garbled, 0.5); 13: умка светит для тебя (skipped, 0.0); 14: в каждом зале каждый день (skipped, 0.0); 15: лишь коснись проснется зал (skipped, 0.0); 21: умка светит для тебя (skipped, 0.0); 22: в каждом зале каждый день (skipped, 0.0); 23: лишь коснись проснется зал (skipped, 0.0)
Clicks at: 11.04, 17.92, 31.90, 33.90, 35.87, 37.84, 38.82, 46.20, 49.28, 49.39, 51.61, 53.58, 55.54, 56.03, 59.48, 59.97, 90.95, 91.90, 92.92, 94.89 s
Intro 0.0 s, outro 17.72 s, longest vocal gap 12.23 s.
