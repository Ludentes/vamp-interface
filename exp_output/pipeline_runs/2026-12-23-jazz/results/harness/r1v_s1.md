# r1v_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/r1v_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.957 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.491 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 49.8 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.69 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.03 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.57 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.66 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 167.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.9 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.79 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.04, 17.23, 22.27 s
Intro 2.03 s, outro 6.26 s, longest vocal gap 0.69 s.
