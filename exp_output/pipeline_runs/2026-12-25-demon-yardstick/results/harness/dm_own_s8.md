# dm_own_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_own_s8.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.962 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.849 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 66.36 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.47 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.85 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.69 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.96 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 49.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.44 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: никто, подсказал, бежать. Of these, only written differently (check by ear): none
Clicks at: 22.82, 31.96, 69.12 s
Intro 2.69 s, outro 7.91 s, longest vocal gap 3.47 s.
