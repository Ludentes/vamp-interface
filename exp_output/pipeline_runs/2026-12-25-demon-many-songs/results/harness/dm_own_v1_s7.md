# dm_own_v1_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_own_v1_s7.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.692 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.846 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.963 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 13.25 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.25 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 2.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.48 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 234.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 234.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.3 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.98 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** dead_air, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: экраны, витрины, весь, музей. Of these, only written differently (check by ear): none
Clicks at: 2.47 s
Intro 1.48 s, outro 5.67 s, longest vocal gap 0.0 s.
