# bl_comfyui_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s3_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.962 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.841 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.41 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.5 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.15 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.04 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.93 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 169.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 269.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.27 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.16 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, динозавр, орет. Of these, only written differently (check by ear): а
Clicks at: 9.68, 22.83, 27.39, 31.96, 33.91, 49.56, 63.91, 77.57 s
Intro 3.04 s, outro 7.88 s, longest vocal gap 3.5 s.
