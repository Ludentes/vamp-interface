# dm_own_v1_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_own_v1_s3.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.615 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.885 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.963 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.1 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.52 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.05 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.57 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 179.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 164.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.48 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.57 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: экраны, музей, парадом, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: кто командует парадом умка умка (garbled, 0.6)
Clicks at: 0.43, 1.27, 9.60 s
Intro 1.57 s, outro 5.79 s, longest vocal gap 0.52 s.
