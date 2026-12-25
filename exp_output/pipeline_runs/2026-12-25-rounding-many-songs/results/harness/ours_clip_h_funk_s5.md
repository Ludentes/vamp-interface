# ours_clip_h_funk_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_h_funk_s5_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.759 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.931 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 34.3 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.8 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.03 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 75.66 | pass (<= 76.0) | provisional |
| room | decay_ms | 164.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 164.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.32 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.94 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: рассказ, мигают, умка, умка, умка, умка, умка. Of these, only written differently (check by ear): рассказ
Lines not found or garbled: 3: кнопки весело мигают (garbled, 0.667)
Clicks at: 35.01 s
Intro 4.03 s, outro 6.87 s, longest vocal gap 0.0 s.
