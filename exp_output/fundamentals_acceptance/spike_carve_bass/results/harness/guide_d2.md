# guide_d2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_carve_bass/guides/jazz_ru_a1_tr5_pexp60fixvib_d2_acc-texture_full_guide.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.682 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.772 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 62.84 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.37 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.15 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.09 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.03 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.1 | pass (<= 76.0) | provisional |
| room | decay_ms | 24.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 24.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.46 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.74 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.625); 7: а в зале шаг и звук стихает (garbled, 0.571)
Clicks at: 1.40, 19.80, 44.50, 51.80, 53.79, 67.80, 68.00, 68.30, 68.40 s
Intro 2.09 s, outro 8.7 s, longest vocal gap 0.37 s.
