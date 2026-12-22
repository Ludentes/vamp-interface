# cov_jazzvt_k2_s6

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazzvt_k2_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.045 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 6 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.227 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 36.15 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 7.01 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.4 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 13.98 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.0 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 68.16 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 159.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.25 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.26 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.0); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (garbled, 0.4); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.25); 7: а в зале шаг и звук стихает (garbled, 0.429); 8: а умка весь музей включает (skipped, 0.2)
Clicks at: 2.00, 37.76, 58.01, 61.00 s
Intro 13.98 s, outro 8.24 s, longest vocal gap 7.01 s.
