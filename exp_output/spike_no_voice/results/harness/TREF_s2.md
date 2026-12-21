# TREF_s2

`/home/newub/w/vamp-interface/exp_output/spike_no_voice/audio/cover/TREF_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.882 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.679 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 140.7 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.76 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.55 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.51 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.74 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 67.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 139.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 169.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.29 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.24 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: закрыли двери свет погас (skipped, 0.25); 2: музей уснул и все молчит (garbled, 0.6)
Clicks at: 135.38 s
Intro 4.51 s, outro 12.86 s, longest vocal gap 1.76 s.
