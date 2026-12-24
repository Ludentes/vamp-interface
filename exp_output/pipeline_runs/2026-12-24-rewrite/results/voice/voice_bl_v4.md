# voice_bl_v4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/builds/blues_ru_v4/audio/vocal_dry.wav` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.861 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 61.55 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.44 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 3.45 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 5.22 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.34 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 39.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.3 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 14.92 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 19 | **FAIL** (<= 3) | provisional |

**Failed:** dead_air, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: в, музее, пультов, ни, ни, на, ношу, флешке, новый, фильм, день. Of these, only written differently (check by ear): none
Lines not found or garbled: 5: опять на флешке новый фильм наверх и вниз бегом (garbled, 0.556)
Clicks at: 8.25, 8.48, 11.51, 16.95, 21.95, 38.45, 57.91, 58.04, 59.34, 61.57, 68.25, 72.16, 73.70, 80.64, 82.60, 84.14, 84.55, 91.24, 93.06 s
Intro 5.22 s, outro 0.08 s, longest vocal gap 3.44 s.
