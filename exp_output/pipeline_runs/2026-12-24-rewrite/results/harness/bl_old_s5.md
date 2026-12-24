# bl_old_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s5_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.825 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.878 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.976 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.91 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.47 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.66 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.94 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.46 | pass (<= 76.0) | provisional |
| room | decay_ms | 164.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 229.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.18 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.57 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: в, и, а, динозавр, орет, за, завис, киоск, а, завис, никто, завис, киоск, умке. Of these, only written differently (check by ear): а, киоск
Clicks at: 1.96, 9.69, 22.83, 31.96, 55.42, 88.58 s
Intro 2.66 s, outro 7.91 s, longest vocal gap 3.47 s.
