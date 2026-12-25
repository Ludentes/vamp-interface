# dm_own_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_own_s4.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.8 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 63.42 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.63 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.65 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 94.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.06 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.81 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 6.52, 10.44, 13.04, 27.39, 33.91, 43.04, 52.17, 58.70, 63.91, 81.49 s
Intro 2.63 s, outro 7.97 s, longest vocal gap 3.56 s.
