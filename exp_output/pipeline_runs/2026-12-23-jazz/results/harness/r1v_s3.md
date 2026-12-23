# r1v_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/r1v_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.929 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.551 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 50.92 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.71 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.25 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.83 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.1 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.28 | pass (<= 76.0) | provisional |
| room | decay_ms | 139.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 157.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.5 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.31 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 36.16 s
Intro 1.83 s, outro 6.26 s, longest vocal gap 0.71 s.
