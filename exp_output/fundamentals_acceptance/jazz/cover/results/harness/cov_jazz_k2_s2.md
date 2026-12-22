# cov_jazz_k2_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazz_k2_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.159 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 5 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.365 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 36.47 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 6.17 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.05 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.78 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 74.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 49.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.97 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.02 | pass (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.2); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (garbled, 0.6); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (garbled, 0.429); 8: а умка весь музей включает (garbled, 0.4)
Intro 2.99 s, outro 8.0 s, longest vocal gap 6.17 s.
