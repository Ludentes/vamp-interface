# cov_jazz_k3_s8

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazz_k3_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.045 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 8 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.763 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 60.27 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.81 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.3 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.61 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 64.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 89.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.89 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.79 | pass (<= 8.0) | provisional |
| artifacts | clicks | 15 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.0); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (skipped, 0.0); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (skipped, 0.286); 8: а умка весь музей включает (skipped, 0.2)
Clicks at: 2.00, 2.50, 4.00, 6.00, 7.50, 12.50, 18.00, 18.50, 20.00, 21.50, 22.00, 23.50, 34.50, 38.00, 57.50 s
Intro 2.3 s, outro 8.7 s, longest vocal gap 0.81 s.
