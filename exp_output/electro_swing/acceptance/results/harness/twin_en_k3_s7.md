# twin_en_k3_s7

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/twin_en_k3_s7_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.892 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.478 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.13 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.8 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.23 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.09 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 59.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 59.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.21 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.8 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 14 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: every hall the whole day through (garbled, 0.5); 15: one soft touch and rooms awake (garbled, 0.667); 16: umka keeps the light for you (skipped, 0.0)
Clicks at: 5.89, 11.80, 12.78, 13.76, 29.92, 36.35, 36.38, 37.37, 45.16, 46.72, 48.19, 81.11, 97.37, 99.34 s
Intro 2.23 s, outro 7.92 s, longest vocal gap 0.0 s.
