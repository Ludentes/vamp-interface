# dm_match_h_reggae_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_h_reggae_s1.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.948 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 34.25 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.09 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 75.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 54.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 54.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.7 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 16.64 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 21.41, 25.70 s
Intro 4.09 s, outro 6.86 s, longest vocal gap 0.0 s.
