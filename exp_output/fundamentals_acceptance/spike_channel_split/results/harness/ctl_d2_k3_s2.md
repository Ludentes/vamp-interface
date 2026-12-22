# ctl_d2_k3_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_channel_split/audio/cover/ctl_d2_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.523 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.76 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 56.34 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.35 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.2 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.29 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.22 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 74.65 | pass (<= 76.0) | provisional |
| room | decay_ms | 32.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 24.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.4 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.06 | pass (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.375); 5: пропала связь киоски не молчат (skipped, 0.0); 6: показывают то что хранят (skipped, 0.0); 7: а в зале шаг и звук стихает (skipped, 0.286)
Clicks at: 2.00, 18.00, 36.00, 43.00, 43.99, 44.50, 45.00, 55.34, 66.00 s
Intro 2.29 s, outro 8.73 s, longest vocal gap 2.35 s.
