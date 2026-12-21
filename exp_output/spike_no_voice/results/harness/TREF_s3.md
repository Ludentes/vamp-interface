# TREF_s3

`/home/newub/w/vamp-interface/exp_output/spike_no_voice/audio/cover/TREF_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.853 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.717 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 150.96 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.53 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.05 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.74 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 67.0 | pass (<= 76.0) | provisional |
| room | decay_ms | 164.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 264.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.67 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.68 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, start_level, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 5: умка я здесь (skipped, 0.333); 18: лампа лишь мигнула раз (garbled, 0.5); 21: умка я здесь (skipped, 0.333)
Clicks at: 52.05 s
Intro 4.05 s, outro 12.82 s, longest vocal gap 0.53 s.
