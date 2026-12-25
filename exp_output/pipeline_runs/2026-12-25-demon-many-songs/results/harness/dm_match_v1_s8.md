# dm_match_v1_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_v1_s8.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.385 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.852 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.16 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.51 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.55 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.66 | pass (<= 76.0) | provisional |
| room | decay_ms | 182.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 182.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.04 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.11 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, весь, музей, кто, командует, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.5); 2: кто командует парадом умка умка (garbled, 0.4)
Clicks at: 10.31 s
Intro 1.55 s, outro 5.79 s, longest vocal gap 0.51 s.
