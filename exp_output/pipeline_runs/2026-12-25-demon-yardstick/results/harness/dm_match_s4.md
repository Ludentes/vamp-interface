# dm_match_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_match_s4.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.987 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.778 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.78 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.48 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.55 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.74 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 124.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.12 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.71 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 15 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: умка. Of these, only written differently (check by ear): none
Clicks at: 13.04, 22.83, 27.39, 31.30, 33.91, 43.04, 49.56, 52.17, 54.78, 58.70, 63.91, 70.44, 73.04, 81.49, 86.09 s
Intro 2.65 s, outro 7.98 s, longest vocal gap 3.48 s.
