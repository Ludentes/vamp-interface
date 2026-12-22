# ctl_c1_k3_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_carve_bass/audio/cover/ctl_c1_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.523 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.763 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 59.68 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.8 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.1 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.3 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.94 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 27.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 29.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.8 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.6 | pass (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.375); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (skipped, 0.286)
Clicks at: 18.00, 36.00, 38.00, 43.00, 43.99, 45.00, 57.76, 63.72 s
Intro 2.3 s, outro 8.56 s, longest vocal gap 0.8 s.
