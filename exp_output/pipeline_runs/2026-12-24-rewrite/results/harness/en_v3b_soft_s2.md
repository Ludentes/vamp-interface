# en_v3b_soft_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/en_v3b_soft_s2_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.933 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.901 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 50.63 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.98 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.06 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.91 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 77.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 82.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.41 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.85 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, ten, them, someone, swing, screens. Of these, only written differently (check by ear): none
Clicks at: 1.36, 52.73 s
Intro 2.06 s, outro 6.61 s, longest vocal gap 0.98 s.
