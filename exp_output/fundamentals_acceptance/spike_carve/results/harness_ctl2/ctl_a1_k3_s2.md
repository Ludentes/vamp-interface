# ctl_a1_k3_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_carve/audio/cover/ctl_a1_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.705 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.65 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 63.0 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 8.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.29 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.98 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 164.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 164.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.03 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.53 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.375); 7: а в зале шаг и звук стихает (garbled, 0.429)
Clicks at: 19.75, 34.28, 43.99, 57.55 s
Intro 2.29 s, outro 8.71 s, longest vocal gap 0.0 s.
