# dm_match_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_match_s1.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.794 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 63.82 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.48 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.64 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.68 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 154.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.2 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.16 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 20.18, 31.96, 33.91, 54.78, 56.62, 63.91, 73.04, 88.66 s
Intro 2.64 s, outro 7.91 s, longest vocal gap 3.48 s.
