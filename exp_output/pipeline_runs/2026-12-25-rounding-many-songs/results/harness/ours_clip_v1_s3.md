# ours_clip_v1_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_v1_s3_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.769 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.889 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.49 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.65 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.26 | pass (<= 76.0) | provisional |
| room | decay_ms | 311.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 284.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.83 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.7 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: весь, музей, умка. Of these, only written differently (check by ear): none
Clicks at: 9.60, 12.79 s
Intro 1.65 s, outro 5.78 s, longest vocal gap 0.49 s.
