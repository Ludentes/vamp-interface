# dm_own_v1_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_own_v1_s8.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.231 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.852 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.31 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.42 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.5 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.54 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.4 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 129.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.64 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.12 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, весь, музей, кто, командует, парадом, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.375); 2: кто командует парадом умка умка (garbled, 0.4)
Intro 1.54 s, outro 5.77 s, longest vocal gap 0.42 s.
