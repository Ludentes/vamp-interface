# dm_tanh_en_v3b_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_en_v3b_s2.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.956 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.885 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 50.74 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.95 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.04 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.17 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.75 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 10.3 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, rolling, swing, screens. Of these, only written differently (check by ear): none
Clicks at: 1.36, 56.36, 60.46 s
Intro 2.04 s, outro 6.62 s, longest vocal gap 0.95 s.
