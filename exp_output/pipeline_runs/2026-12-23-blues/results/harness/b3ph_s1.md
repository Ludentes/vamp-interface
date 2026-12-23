# b3ph_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3ph_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.812 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.491 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 61.59 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.59 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.6 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.78 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.66 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.88 | pass (<= 76.0) | provisional |
| room | decay_ms | 234.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 144.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.51 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.64 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 31.30, 61.95, 79.78, 81.92 s
Intro 2.78 s, outro 7.91 s, longest vocal gap 3.59 s.
