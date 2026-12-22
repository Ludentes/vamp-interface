# cov_jazz_k2_s8

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazz_k2_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.023 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 8 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.315 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 32.34 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 10.22 | **FAIL** (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 16.0 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.43 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 76.92 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 57.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 57.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.6 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.24 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, melody_shape, longest_vocal_gap, trailing_silence, first_vocal, register_p90
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.0); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (skipped, 0.0); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (skipped, 0.0); 8: а умка весь музей включает (skipped, 0.2)
Clicks at: 38.00 s
Intro 16.0 s, outro 8.5 s, longest vocal gap 10.22 s.
