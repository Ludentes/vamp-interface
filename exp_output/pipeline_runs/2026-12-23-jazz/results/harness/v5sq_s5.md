# v5sq_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v5sq_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.881 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.494 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 53.57 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.83 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.95 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.77 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.17 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.15 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 189.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.03 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.37 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 1.19, 19.33, 60.44, 61.35 s
Intro 1.77 s, outro 3.42 s, longest vocal gap 0.83 s.
