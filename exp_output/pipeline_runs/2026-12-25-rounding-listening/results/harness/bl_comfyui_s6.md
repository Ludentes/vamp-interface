# bl_comfyui_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s6_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.949 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.825 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.62 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.48 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.4 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.67 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.24 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 177.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.17 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.15 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: орет, экран, третий, зал. Of these, only written differently (check by ear): none
Clicks at: 14.34, 22.83, 33.91 s
Intro 2.67 s, outro 7.9 s, longest vocal gap 3.48 s.
