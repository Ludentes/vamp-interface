# CawScar_s3

`/home/newub/w/vamp-interface/exp_output/spike_no_voice/audio/cover/CawScar_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.735 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 6 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.508 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 117.93 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 19.22 | **FAIL** (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.95 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.06 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.17 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 67.2 | pass (<= 76.0) | provisional |
| room | decay_ms | 174.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 164.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.82 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.94 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, longest_vocal_gap, start_level, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 13: умка я здесь (garbled, 0.667); 15: умка я здесь (garbled, 0.667); 17: ночь звонок не умолкал (skipped, 0.0); 18: лампа лишь мигнула раз (skipped, 0.0); 19: пусть и связь порвет гроза (skipped, 0.0); 20: но рассказ живет у нас (skipped, 0.0); 21: умка я здесь (skipped, 0.333); 23: умка я здесь (skipped, 0.333)
Clicks at: 52.05, 107.02 s
Intro 4.06 s, outro 12.82 s, longest vocal gap 19.22 s.
