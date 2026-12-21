# twin_ru_k3_s2

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/twin_ru_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.836 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.524 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 91.51 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.52 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.15 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.02 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.65 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 69.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.92 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.75 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 13: умка светит для тебя (garbled, 0.5); 24: умка светит для тебя (garbled, 0.5)
Clicks at: 3.59, 31.47, 34.81, 37.37, 39.09, 41.59, 43.25, 72.78, 94.42, 97.37 s
Intro 2.02 s, outro 7.87 s, longest vocal gap 0.52 s.
