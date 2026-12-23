# chiA_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/chiA_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.866 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.429 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 52.65 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.68 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.4 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.8 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.3 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.1 | pass (<= 76.0) | provisional |
| room | decay_ms | 79.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 79.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.24 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.42 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 0.90, 8.62, 9.98, 45.44, 59.98 s
Intro 1.8 s, outro 6.17 s, longest vocal gap 0.68 s.
