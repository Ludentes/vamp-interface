# dm_tanh_v1_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_v1_s7.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.538 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.88 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.926 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.61 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.37 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.85 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.61 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 294.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 294.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.16 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.91 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, музей, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.625); 2: кто командует парадом умка умка (garbled, 0.6)
Clicks at: 2.48, 10.41, 11.09 s
Intro 1.61 s, outro 5.81 s, longest vocal gap 0.37 s.
