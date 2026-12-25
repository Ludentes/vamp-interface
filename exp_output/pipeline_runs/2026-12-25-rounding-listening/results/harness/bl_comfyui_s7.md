# bl_comfyui_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.987 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.802 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.47 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.75 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.55 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.6 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.0 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 184.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 217.0 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.81 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.87 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 13 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: умка. Of these, only written differently (check by ear): none
Clicks at: 1.96, 22.83, 27.39, 30.57, 31.96, 41.09, 45.01, 54.13, 55.42, 56.62, 73.04, 84.13, 93.69 s
Intro 2.6 s, outro 7.89 s, longest vocal gap 3.75 s.
