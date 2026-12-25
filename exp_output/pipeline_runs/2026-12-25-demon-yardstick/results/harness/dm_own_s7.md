# dm_own_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_own_s7.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.987 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.778 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 65.91 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.32 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.59 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.41 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 54.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 124.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.53 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.3 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: фильм. Of these, only written differently (check by ear): none
Clicks at: 6.52, 13.04, 27.39, 93.69 s
Intro 2.59 s, outro 7.95 s, longest vocal gap 3.32 s.
