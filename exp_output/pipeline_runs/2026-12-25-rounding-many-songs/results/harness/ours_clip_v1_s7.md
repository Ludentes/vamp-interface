# ours_clip_v1_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_v1_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.538 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.846 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.963 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.59 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.43 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.5 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 2.8 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.61 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 71.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 192.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 219.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.65 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.36 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, dead_air
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, весь, музей, парадом. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.375)
Clicks at: 11.09 s
Intro 1.61 s, outro 5.77 s, longest vocal gap 0.43 s.
