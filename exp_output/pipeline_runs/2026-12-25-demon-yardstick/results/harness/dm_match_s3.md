# dm_match_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_match_s3.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.975 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.786 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.38 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.51 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.69 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.87 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 254.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.55 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.25 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, динозавр. Of these, only written differently (check by ear): а, динозавр
Clicks at: 13.04, 22.83, 73.04 s
Intro 2.69 s, outro 7.91 s, longest vocal gap 3.51 s.
