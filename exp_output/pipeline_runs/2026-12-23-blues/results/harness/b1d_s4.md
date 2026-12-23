# b1d_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.892 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.566 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 60.68 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.62 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.7 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.64 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.22 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.87 | pass (<= 76.0) | provisional |
| room | decay_ms | 142.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 84.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.73 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.7 | pass (<= 8.0) | provisional |
| artifacts | clicks | 15 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 8.87, 14.29, 16.30, 43.69, 48.26, 55.08, 56.70, 64.55, 73.69, 74.64, 75.64, 80.16, 81.88, 82.82, 88.57 s
Intro 2.64 s, outro 9.77 s, longest vocal gap 3.62 s.
