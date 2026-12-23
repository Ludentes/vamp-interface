# b1d_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.904 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.525 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 59.98 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.58 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.2 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.67 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.81 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.76 | pass (<= 76.0) | provisional |
| room | decay_ms | 119.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 112.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.35 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.96 | pass (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.60, 20.09, 20.86, 22.82, 41.08, 41.73, 44.97, 56.05, 61.95, 82.82 s
Intro 2.67 s, outro 9.84 s, longest vocal gap 3.58 s.
