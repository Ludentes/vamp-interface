# bl_comfyui_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s4_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.962 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.857 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 61.88 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.5 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.62 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.11 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.46 | pass (<= 76.0) | provisional |
| room | decay_ms | 117.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 124.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.43 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.65 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 16 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, динозавр, орет. Of these, only written differently (check by ear): а
Clicks at: 10.44, 11.74, 13.04, 16.96, 22.17, 22.83, 27.39, 31.30, 31.96, 33.91, 54.78, 58.70, 65.22, 70.44, 73.04, 76.07 s
Intro 2.62 s, outro 7.97 s, longest vocal gap 3.82 s.
