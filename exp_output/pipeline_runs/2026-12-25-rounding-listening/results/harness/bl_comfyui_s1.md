# bl_comfyui_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s1_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.975 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.896 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.71 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.7 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.66 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.45 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 134.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.68 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.47 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: орет, экран. Of these, only written differently (check by ear): орет
Clicks at: 22.83, 27.39, 31.96, 33.91, 56.62, 63.91, 73.04 s
Intro 2.66 s, outro 7.9 s, longest vocal gap 3.56 s.
