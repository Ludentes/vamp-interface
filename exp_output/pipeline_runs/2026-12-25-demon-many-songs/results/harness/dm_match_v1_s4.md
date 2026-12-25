# dm_match_v1_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_v1_s4.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.615 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.885 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.963 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 11.74 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.84 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.5 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 134.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.54 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.67 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, весь, музей. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.375)
Clicks at: 8.58, 10.42 s
Intro 1.5 s, outro 5.8 s, longest vocal gap 0.84 s.
