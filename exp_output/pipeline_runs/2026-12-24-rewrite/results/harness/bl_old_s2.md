# bl_old_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s2_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.9 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.921 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.3 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.5 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.8 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.6 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 184.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 192.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.27 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.2 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, а, за, за, завис, киоск, киоск, умке. Of these, only written differently (check by ear): а, киоск, умке
Clicks at: 1.96, 6.95, 13.70, 20.22, 22.82, 31.96, 54.78, 55.42, 73.04 s
Intro 2.65 s, outro 7.92 s, longest vocal gap 3.5 s.
