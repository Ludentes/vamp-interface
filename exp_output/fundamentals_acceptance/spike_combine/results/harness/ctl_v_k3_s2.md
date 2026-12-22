# ctl_v_k3_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_combine/audio/cover/ctl_v_k3_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.773 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.642 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 63.01 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 8.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.28 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.76 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 75.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 159.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 159.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.71 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.19 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: мы входим в зал а гид с планшетом (garbled, 0.625)
Clicks at: 7.49, 19.75, 57.55 s
Intro 2.28 s, outro 8.71 s, longest vocal gap 0.0 s.
