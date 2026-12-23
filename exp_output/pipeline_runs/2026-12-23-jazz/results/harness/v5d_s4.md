# v5d_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v5d_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.896 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.389 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 51.67 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.79 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.4 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.02 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.28 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.11 | pass (<= 76.0) | provisional |
| room | decay_ms | 87.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 92.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.47 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.26 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 0.89, 20.44, 59.98 s
Intro 2.02 s, outro 6.18 s, longest vocal gap 0.79 s.
