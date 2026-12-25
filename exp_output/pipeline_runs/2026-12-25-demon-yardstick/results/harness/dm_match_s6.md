# dm_match_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_match_s6.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.911 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.825 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 63.36 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.41 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.55 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.66 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.75 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 184.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.07 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.08 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: погас, экран, никто, бежать, никто, третий, зал. Of these, only written differently (check by ear): none
Clicks at: 13.04, 22.82, 33.91, 58.70, 73.04, 84.56, 93.70 s
Intro 2.66 s, outro 7.9 s, longest vocal gap 3.41 s.
