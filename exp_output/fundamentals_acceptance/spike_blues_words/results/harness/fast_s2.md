# fast_s2

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/audio/cover/fast_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.804 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.36 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 92.26 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.6 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.55 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.7 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.46 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.37 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 72.88 | pass (<= 76.0) | provisional |
| room | decay_ms | 127.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 164.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.59 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.05 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: нажал и на киоски ролики летят (garbled, 0.667)
Clicks at: 9.81, 26.84, 32.30, 41.90, 48.36 s
Intro 2.46 s, outro 7.78 s, longest vocal gap 0.6 s.
