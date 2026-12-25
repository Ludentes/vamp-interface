# dm_tanh_v1_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_v1_s3.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.538 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.957 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.852 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 10.89 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.58 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.95 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.64 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 69.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 244.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 276.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.82 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.34 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: весь, музей, кто, парадом, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: кто командует парадом умка умка (garbled, 0.4)
Intro 1.64 s, outro 5.86 s, longest vocal gap 1.58 s.
