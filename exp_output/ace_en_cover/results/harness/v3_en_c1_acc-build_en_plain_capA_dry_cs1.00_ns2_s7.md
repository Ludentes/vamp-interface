# v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns2_s7

`/home/newub/w/vamp-interface/exp_output/ace_en_cover/audio/cover/v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns2_s7_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.937 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.853 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 171.14 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.67 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.5 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 6.95 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 4.25 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.51 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 67.16 | pass (<= 76.0) | provisional |
| room | decay_ms | 124.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 199.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.38 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.22 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** dead_air, trailing_silence, start_level, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 19.71 s
Intro 4.25 s, outro 13.1 s, longest vocal gap 0.67 s.
