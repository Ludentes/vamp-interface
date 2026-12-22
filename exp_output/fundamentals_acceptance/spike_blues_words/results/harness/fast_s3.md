# fast_s3

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.714 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.39 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.07 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.86 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.85 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.66 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.83 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 72.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 104.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.48 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.84 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape, trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: пять пультов на столе а толку нет (skipped, 0.286); 2: пять пультов на столе а толку нет (skipped, 0.286); 6: нажал и на киоски ролики летят (garbled, 0.5)
Clicks at: 24.58, 28.24, 35.02, 87.74 s
Intro 2.66 s, outro 7.64 s, longest vocal gap 0.86 s.
