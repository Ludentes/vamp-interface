# ours_clip_v1_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_v1_s4_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.538 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.88 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.926 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.05 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.57 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.5 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 129.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.35 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.32 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** intelligibility_ru, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, весь, музей, кто. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.375)
Clicks at: 8.65 s
Intro 1.5 s, outro 5.77 s, longest vocal gap 0.57 s.
