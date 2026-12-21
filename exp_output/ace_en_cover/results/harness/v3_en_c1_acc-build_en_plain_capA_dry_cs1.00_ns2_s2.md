# v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns2_s2

`/home/newub/w/vamp-interface/exp_output/ace_en_cover/audio/cover/v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns2_s2_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.949 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.858 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 174.63 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.55 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.81 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.98 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 67.16 | pass (<= 76.0) | provisional |
| room | decay_ms | 269.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 269.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 14.52 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.05 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 14.49, 19.71, 32.26, 170.40 s
Intro 3.81 s, outro 12.64 s, longest vocal gap 0.0 s.
