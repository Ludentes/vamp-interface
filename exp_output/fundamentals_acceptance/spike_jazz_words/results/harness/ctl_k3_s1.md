# ctl_k3_s1

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_jazz_words/audio/cover/ctl_k3_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.159 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 4 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.716 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 57.64 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.97 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.49 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.79 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 74.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 72.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 187.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.62 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.5 | pass (<= 8.0) | provisional |
| artifacts | clicks | 14 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (skipped, 0.0); 2: и каждый зал встречает светом (garbled, 0.4); 3: идет к витрине гость несмело (garbled, 0.4); 4: а свет находит гостя смело (garbled, 0.4); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (skipped, 0.286); 8: а умка весь музей включает (garbled, 0.4)
Clicks at: 0.50, 1.00, 1.50, 2.00, 2.50, 4.00, 7.50, 8.00, 18.50, 23.50, 34.50, 43.00, 66.00, 66.50 s
Intro 2.49 s, outro 8.44 s, longest vocal gap 1.97 s.
