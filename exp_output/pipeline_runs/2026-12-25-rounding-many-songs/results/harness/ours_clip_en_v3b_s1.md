# ours_clip_en_v3b_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_en_v3b_s1_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.967 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.893 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 54.08 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.65 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.88 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.19 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 74.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.05 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.47 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, internets, out. Of these, only written differently (check by ear): none
Clicks at: 0.46, 14.97, 21.36 s
Intro 1.88 s, outro 6.6 s, longest vocal gap 0.65 s.
