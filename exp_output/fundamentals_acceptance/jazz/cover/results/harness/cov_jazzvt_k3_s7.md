# cov_jazzvt_k3_s7

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazzvt_k3_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.114 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 5 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.755 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 58.02 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.81 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.9 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.3 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.88 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.08 | pass (<= 76.0) | provisional |
| room | decay_ms | 44.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 37.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.31 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.25 | pass (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.0); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (skipped, 0.0); 5: пропала связь киоски не молчат (garbled, 0.6); 6: показывают то что хранят (skipped, 0.25); 7: а в зале шаг и звук стихает (garbled, 0.429); 8: а умка весь музей включает (garbled, 0.4)
Clicks at: 2.50, 7.50, 12.50, 18.50, 20.00, 21.50, 23.50, 38.00, 41.00, 44.50, 55.50, 57.50 s
Intro 2.3 s, outro 8.69 s, longest vocal gap 0.81 s.
