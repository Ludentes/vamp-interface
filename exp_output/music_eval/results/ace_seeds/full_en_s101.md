# full_en_s101

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/full_en_s101_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.897 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 94.34 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.21 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.15 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 4.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 13.98 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.42 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 70.35 | pass (<= 76.0) | provisional |
| room | decay_ms | 224.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 339.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.85 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.61 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** dead_air, start_level
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 9: sentinel keeps the watch the player lights each screen (garbled, 0.444)
Clicks at: 55.30, 66.30 s
Intro 13.98 s, outro 4.45 s, longest vocal gap 2.21 s.
