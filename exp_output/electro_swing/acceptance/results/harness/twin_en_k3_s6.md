# twin_en_k3_s6

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/twin_en_k3_s6_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.899 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.414 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.8 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.24 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.6 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 104.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.73 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.34 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 17 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 15: one soft touch and rooms awake (garbled, 0.667); 16: umka keeps the light for you (skipped, 0.0)
Clicks at: 0.48, 1.96, 4.91, 6.35, 9.83, 10.58, 11.77, 13.76, 17.70, 27.53, 41.30, 68.84, 74.07, 96.39, 97.37, 98.35, 99.34 s
Intro 2.24 s, outro 7.93 s, longest vocal gap 0.0 s.
