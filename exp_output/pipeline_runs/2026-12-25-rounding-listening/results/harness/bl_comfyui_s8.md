# bl_comfyui_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_comfyui_s8_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.962 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.864 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 61.51 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.81 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.2 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.05 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.39 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.26 | pass (<= 76.0) | provisional |
| room | decay_ms | 134.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 179.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.44 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.59 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, динозавр, орет. Of these, only written differently (check by ear): none
Clicks at: 22.83, 33.92, 60.63 s
Intro 3.05 s, outro 7.92 s, longest vocal gap 3.81 s.
