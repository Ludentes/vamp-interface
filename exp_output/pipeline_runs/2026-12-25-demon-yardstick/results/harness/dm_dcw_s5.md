# dm_dcw_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_dcw_s5.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.802 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 63.26 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.44 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.05 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.62 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.92 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 149.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 184.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.22 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.27 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 22.83, 31.96 s
Intro 2.62 s, outro 7.93 s, longest vocal gap 3.44 s.
