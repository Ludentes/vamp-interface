# cov_jazz_k3_s4

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_jazz_k3_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.432 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.757 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.76 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.49 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.85 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.31 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.06 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 77.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 77.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.56 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.85 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.375); 4: а свет находит гостя смело (garbled, 0.4); 7: а в зале шаг и звук стихает (skipped, 0.286); 8: а умка весь музей включает (garbled, 0.6)
Clicks at: 2.00, 7.50, 57.50, 66.00, 66.50 s
Intro 2.31 s, outro 8.7 s, longest vocal gap 0.49 s.
