# v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s3

`/home/newub/w/vamp-interface/exp_output/ace_en_cover/audio/cover/v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s3_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.962 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.869 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 173.95 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.43 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.4 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.83 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.05 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 67.25 | pass (<= 76.0) | provisional |
| room | decay_ms | 351.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 14.07 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.27 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** trailing_silence, start_level, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 83.16 s
Intro 3.83 s, outro 12.87 s, longest vocal gap 0.43 s.
