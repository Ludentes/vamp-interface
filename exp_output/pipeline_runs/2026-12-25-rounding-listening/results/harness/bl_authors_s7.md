# bl_authors_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-listening/audio/bl_authors_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.825 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.88 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.34 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.5 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.61 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.81 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 127.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 179.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.74 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.2 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 1.96, 6.52, 22.83, 27.39, 31.96, 40.40, 54.13, 54.78, 63.91, 73.04, 84.13, 93.69 s
Intro 2.61 s, outro 7.96 s, longest vocal gap 3.34 s.
