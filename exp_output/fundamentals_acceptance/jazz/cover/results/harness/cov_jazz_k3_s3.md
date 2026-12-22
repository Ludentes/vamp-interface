# cov_jazz_k3_s3

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazz_k3_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.273 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.817 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 58.46 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.9 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.65 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.47 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.75 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.09 | pass (<= 76.0) | provisional |
| room | decay_ms | 94.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 39.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.73 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.97 | pass (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (garbled, 0.6); 3: идет к витрине гость несмело (garbled, 0.4); 5: пропала связь киоски не молчат (skipped, 0.2); 6: показывают то что хранят (skipped, 0.25); 7: а в зале шаг и звук стихает (garbled, 0.429); 8: а умка весь музей включает (garbled, 0.4)
Clicks at: 0.50, 0.80, 1.80, 2.00, 7.50, 34.50, 44.50, 50.00, 66.00, 66.51, 66.80, 68.00 s
Intro 2.47 s, outro 8.48 s, longest vocal gap 0.9 s.
