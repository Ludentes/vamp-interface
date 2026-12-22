# cov_jazzvt_k2_s8

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazzvt_k2_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.205 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 6 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.397 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 35.3 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 6.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 6.92 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.58 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 76.96 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 44.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 119.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.0 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.42 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, melody_shape, trailing_silence, register_p90
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (skipped, 0.2); 3: идет к витрине гость несмело (skipped, 0.0); 4: а свет находит гостя смело (skipped, 0.2); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (garbled, 0.571)
Clicks at: 38.00 s
Intro 6.92 s, outro 8.69 s, longest vocal gap 6.82 s.
