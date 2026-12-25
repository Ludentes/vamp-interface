# dm_tanh_v1_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_v1_s6.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.462 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.68 | **FAIL** (>= 0.75) | gate |
| melody | notes_readable | 0.926 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.42 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.36 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.35 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.5 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 69.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 334.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 334.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.06 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.53 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, melody_notes, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, сияет, весь, музей, парадом. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.375)
Clicks at: 2.53, 10.31, 11.08, 11.09, 12.28 s
Intro 1.5 s, outro 5.76 s, longest vocal gap 0.36 s.
