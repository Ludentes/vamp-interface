## Sensitivity

### silence/drop/repeat

| label | structure.longest_vocal_gap_s | structure.longest_dead_air_s | completeness.skipped_lines | completeness.repeated_lines | completeness.line_coverage_mean | intelligibility.word_recall |
|---|---|---|---|---|---|---|
| A_clean | 25.7 | 14.9 | 0 | 0 | 0.845 | 0.826 |
| A_reencode_wav | 25.7 | 14.9 | 0 | 0 | 0.845 | 0.826 |
| A_silence_6s | 31.7 | 14.9 | 0 | 0 | 0.817 | 0.797 |
| A_silence_12s | 37.7 | 14.9 | 0 | 0 | 0.817 | 0.797 |
| A_drop_line2 | 25.7 | 14.9 | 1 | 0 | 0.72 | 0.696 |
| A_repeat_line2 | 25.7 | 14.9 | 0 | 1 | 0.845 | 0.826 |

### reverb

| label | room.decay_ms | room.tail_db | room.decay_ms_early | room.decay_ms_late | room.decay_late_minus_early_ms | timbre.hf_hnr_db | timbre.peak_ringing_db | intelligibility.word_recall | aesthetics.audiobox.PQ | aesthetics.songeval.mean |
|---|---|---|---|---|---|---|---|---|---|---|
| A_clean | 279 | -13.2 | 150 | 339 | 190 | 5.4 | 8.35 | 0.826 | 8.1 | 3.21 |
| A_reverb_low | 269 | -14.8 | 185 | 354 | 170 | 4.93 | 8.03 | 0.812 | 8.11 | 3.29 |
| A_reverb_mid | 469 | -12.9 | 339 | 526 | 187 | 3.56 | 5.76 | 0.725 | 8.16 | 3.36 |
| A_reverb_high | 723 | -5.5 | 1e+03 | 444 | -559 | 1.73 | 6.22 | 0.217 | 7.91 | 2.74 |
| A_reverb_late_mid | 244 | -12.6 | 155 | 551 | 397 | 4.45 | 8.22 | 0.783 | 8.15 | 3.21 |
| A_reverb_late_high | 299 | -12.1 | 160 | 439 | 279 | 2.73 | 7.8 | 0.594 | 8.08 | 3.08 |

### pitch/register

| label | register.f0_median_midi | register.f0_p90_midi | intelligibility.word_recall |
|---|---|---|---|
| A_clean | 66.2 | 70.2 | 0.826 |
| A_pitch_-3 | 63.5 | 67.2 | 0.783 |
| A_pitch_+3 | 69.2 | 73.2 | 0.783 |

### metallic

| label | timbre.hf_hnr_db | timbre.lf_hnr_db | timbre.flatness_4_8k | timbre.peak_ringing_db | timbre.hf_ratio_db | aesthetics.audiobox.PQ | aesthetics.songeval.mean |
|---|---|---|---|---|---|---|---|
| A_clean | 5.4 | 26.8 | 0.0681 | 8.35 | -21.9 | 8.1 | 3.21 |
| A_ringmod_0.3 | 5.17 | 20.6 | 0.0871 | 7.93 | -21.6 | 8.05 | 3 |
| A_ringmod_0.6 | 2.47 | 18.9 | 0.12 | 6.59 | -20.6 | 7.76 | 2.41 |
| A_comb_0.5 | 4.64 | 26.5 | 0.0569 | 13.4 | -21.6 | 8.16 | 3.03 |
| A_comb_0.8 | 3.81 | 22.5 | 0.037 | 19.3 | -18.9 | 8.11 | 2.64 |

### clicks/noise

| label | artifacts.clicks | intelligibility.word_recall | timbre.hf_hnr_db | structure.longest_vocal_gap_s | aesthetics.audiobox.PQ | aesthetics.songeval.mean |
|---|---|---|---|---|---|---|
| A_clean | 0 | 0.826 | 5.4 | 25.7 | 8.1 | 3.21 |
| A_clicks_5 | 5 | 0.812 | 5.39 | 25.7 | 8.1 | 3.18 |
| A_clicks_20 | 20 | 0.826 | 5.47 | 25.7 | 8.07 | 3.14 |
| A_noise_20dB | 0 | 0.754 | 6.29 | 25.7 | 6.57 | 3.17 |
| A_noise_10dB | 0 | 0.739 | 7.3 | 25.7 | 6.22 | 3.07 |
| A_noise_0dB | 0 | 0.638 | 9.61 | 25.9 | 5.36 | 2.63 |

### start / energy arc

| label | start.first_vocal_s | start.start_mix_rel_db_30 | start.start_mix_rel_db_40 | start.start_vocal_rel_db_40 | start.start_onset_ratio_30 | structure.longest_vocal_gap_s |
|---|---|---|---|---|---|---|
| A_clean | 39.8 | -15 | -13.4 | -20 | 1.23 | 25.7 |
| A_intro_trimmed | 5.24 | -1.25 | -2.13 | -1.88 | 3.24 | 25.7 |
| B_clean | 13.5 | -2.13 | -1.8 | -2.67 | 1.2 | 1.76 |
| B_intro_plus10s | 23.5 | -3.18 | -2.57 | -4.58 | 1.14 | 1.76 |
| B_intro_plus20s | 33.5 | -4.94 | -3.51 | -7.72 | 1.07 | 1.76 |
| B_start_minus6dB | 13.5 | -7.1 | -6.78 | -6.8 | 1.2 | 1.76 |
| B_start_minus10dB | 13.5 | -11.1 | -10.8 | -10.8 | 1.21 | 1.76 |
| A_silence_6s | 39.8 | -14.8 | -13.1 | -19.4 | 1.3 | 31.7 |

### melody (base B, true score)

| label | melody.transpose_st | melody.pitch_acc_50c | melody.pitch_acc_50c_transp | melody.chroma_acc_50c | melody.onset_f1_100ms | melody.dtw_acc_transp | melody.dtw_chance_transp | melody.dtw_kappa |
|---|---|---|---|---|---|---|---|---|
| B_clean | 0 | 0.841 | 0.841 | 0.841 | 0.784 | 0.924 | 0.583 | 0.818 |
| B_pitch_-12 | -12 | 0 | 0.772 | 0.772 | 0.819 | 0.863 | 0.587 | 0.669 |
| B_pitch_-3 | -3 | 0 | 0.821 | 0 | 0.814 | 0.908 | 0.579 | 0.781 |
| B_pitch_+3 | 3 | 0.001 | 0.835 | 0.001 | 0.817 | 0.92 | 0.577 | 0.81 |
| B_pitch_+12 | 12 | 0 | 0.843 | 0.843 | 0.822 | 0.927 | 0.599 | 0.817 |
| B_wrongscore_ru_s5 | 0 | 0.151 | 0.151 | 0.154 | 0.301 | 0.507 | 0.447 | 0.108 |
| B_wrongscore_en_S2 | 3 | 0.099 | 0.167 | 0.099 | 0.253 | 0.47 | 0.474 | -0.008 |
| B_stretch_1.08 | 0 | 0.337 | 0.337 | 0.337 | 0.297 | 0.923 | 0.574 | 0.82 |

### Repeatability: same audio re-encoded (fresh separation and ASR)

| metric | A_clean | re-encoded |
|---|---|---|
| intelligibility.word_recall | 0.826 | 0.826 |
| intelligibility.cer | 0.14 | 0.14 |
| completeness.skipped_lines | 0 | 0 |
| completeness.repeated_lines | 0 | 0 |
| completeness.garbled_lines | 1 | 1 |
| completeness.line_coverage_mean | 0.845 | 0.845 |
| structure.longest_vocal_gap_s | 25.7 | 25.7 |
| structure.longest_dead_air_s | 14.9 | 14.9 |
| structure.vocal_gap_time_over_1p5s | 29.4 | 29.4 |
| structure.intro_s | 39.8 | 39.8 |
| structure.outro_s | 3.36 | 3.36 |
| structure.trailing_silence_s | 3.4 | 3.4 |
| structure.tail_fade_db | -46.9 | -46.9 |
| start.first_vocal_s | 39.8 | 39.8 |
| start.start_mix_rel_db_30 | -15 | -15 |
| start.start_mix_rel_db_40 | -13.4 | -13.4 |
| start.start_vocal_rel_db_40 | -20 | -20 |
| start.start_onset_ratio_30 | 1.23 | 1.23 |
| register.f0_median_midi | 66.2 | 66.2 |
| register.f0_p90_midi | 70.2 | 70.2 |
| room.decay_ms | 279 | 279 |
| room.tail_db | -13.2 | -13.2 |
| room.decay_ms_early | 150 | 150 |
| room.decay_ms_late | 339 | 339 |
| room.decay_late_minus_early_ms | 190 | 190 |
| timbre.hf_hnr_db | 5.4 | 5.48 |
| timbre.lf_hnr_db | 26.8 | 26.7 |
| timbre.flatness_4_8k | 0.0681 | 0.0681 |
| timbre.peak_ringing_db | 8.35 | 8.35 |
| timbre.hf_ratio_db | -21.9 | -21.9 |
| artifacts.clicks | 0 | 0 |
| aesthetics.songeval.mean | 3.21 | 3.21 |
| aesthetics.audiobox.PQ | 8.1 | 8.1 |
| aesthetics.audiobox.CE | 6.62 | 6.62 |

## ACE seeds: spread within a setting (16 seeds each)

| metric | full_en mean ± sd | full_ru mean ± sd | umka_en mean ± sd | umka_ru mean ± sd |
|---|---|---|---|---|
| intelligibility.word_recall | 0.807 ± 0.083 | 0.689 ± 0.13 | 0.496 ± 0.2 | 0.635 ± 0.11 |
| intelligibility.cer | 0.175 ± 0.083 | 0.225 ± 0.13 | 0.584 ± 0.6 | 0.217 ± 0.12 |
| completeness.skipped_lines | 1.31 ± 1.3 | 2.75 ± 2.4 | 3.12 ± 2.1 | 0.875 ± 1.2 |
| completeness.repeated_lines | 0.0625 ± 0.24 | 0 ± 0 | 0 ± 0 | 0.125 ± 0.33 |
| completeness.garbled_lines | 1.88 ± 1.2 | 2.38 ± 1.4 | 1.19 ± 1.1 | 1.88 ± 1.1 |
| completeness.line_coverage_mean | 0.835 ± 0.078 | 0.753 ± 0.15 | 0.514 ± 0.2 | 0.747 ± 0.12 |
| structure.longest_vocal_gap_s | 3.89 ± 2.7 | 4.51 ± 2.8 | 15 ± 8.6 | 6.22 ± 4.4 |
| structure.longest_dead_air_s | 1.43 ± 0.93 | 1.38 ± 0.62 | 4.5 ± 3.8 | 1.51 ± 0.98 |
| structure.vocal_gap_time_over_1p5s | 6.92 ± 4.5 | 12 ± 6.8 | 23.2 ± 12 | 15.2 ± 7.9 |
| structure.intro_s | 9.62 ± 3.8 | 16.5 ± 2.3 | 34.6 ± 17 | 27.1 ± 11 |
| structure.outro_s | 8.33 ± 4.4 | 9.88 ± 5 | 11.5 ± 14 | 18.9 ± 13 |
| structure.trailing_silence_s | 6.07 ± 2.6 | 2.57 ± 1.2 | 8.43 ± 7.1 | 4.38 ± 2.5 |
| structure.tail_fade_db | -16.6 ± 18 | -28.9 ± 7.5 | -20.8 ± 19 | -23.2 ± 16 |
| start.first_vocal_s | 9.62 ± 3.8 | 16.5 ± 2.3 | 34.6 ± 17 | 27.1 ± 11 |
| start.start_mix_rel_db_30 | -6.36 ± 0.9 | -8.08 ± 1.7 | -9.47 ± 4.6 | -8.65 ± 2.4 |
| start.start_mix_rel_db_40 | -4.91 ± 1.3 | -6.22 ± 1.4 | -6.85 ± 3.3 | -6.36 ± 2.4 |
| start.start_vocal_rel_db_40 | -3.87 ± 1 | -4.8 ± 1.4 | -29.9 ± 43 | -16.5 ± 27 |
| start.start_onset_ratio_30 | 1.11 ± 0.16 | 0.956 ± 0.2 | 1.03 ± 0.59 | 0.986 ± 0.33 |
| register.f0_median_midi | 67.3 ± 0.91 | 66.2 ± 1.3 | 67.5 ± 1.5 | 66.7 ± 0.93 |
| register.f0_p90_midi | 70.8 ± 0.95 | 70.2 ± 0.81 | 71.2 ± 1.5 | 70.8 ± 1.1 |
| room.decay_ms | 195 ± 55 | 182 ± 42 | 213 ± 90 | 195 ± 59 |
| room.tail_db | -16.8 ± 3.6 | -17.8 ± 2.2 | -15.9 ± 3.6 | -16.7 ± 1.9 |
| room.decay_ms_early | 197 ± 66 | 180 ± 66 | 176 ± 66 | 155 ± 72 |
| room.decay_ms_late | 255 ± 1.1e+02 | 279 ± 70 | 281 ± 2.2e+02 | 302 ± 1.5e+02 |
| room.decay_late_minus_early_ms | 58.1 ± 1.3e+02 | 98.7 ± 1.2e+02 | 105 ± 2.4e+02 | 147 ± 1.6e+02 |
| timbre.hf_hnr_db | 5.99 ± 0.94 | 4.35 ± 0.9 | 6.35 ± 2.4 | 5.27 ± 1.1 |
| timbre.lf_hnr_db | 25.9 ± 1.5 | 24 ± 1.5 | 27 ± 3.8 | 26 ± 1.7 |
| timbre.flatness_4_8k | 0.0699 ± 0.012 | 0.0964 ± 0.021 | 0.0709 ± 0.037 | 0.0718 ± 0.014 |
| timbre.peak_ringing_db | 8.19 ± 1.5 | 8.5 ± 1.2 | 10.1 ± 2.6 | 9.86 ± 2.7 |
| timbre.hf_ratio_db | -24.9 ± 1.6 | -21.6 ± 1.5 | -26 ± 4.9 | -24 ± 1.7 |
| artifacts.clicks | 1.56 ± 1.3 | 3.69 ± 2.6 | 0.5 ± 0.71 | 1.62 ± 1.7 |
| aesthetics.songeval.mean | 3.68 ± 0.18 | 3.69 ± 0.21 | 3.31 ± 0.44 | 3.43 ± 0.13 |
| aesthetics.audiobox.PQ | 8.31 ± 0.064 | 8.32 ± 0.047 | 7.99 ± 0.15 | 8.19 ± 0.06 |
| aesthetics.audiobox.CE | 7.65 ± 0.16 | 7.7 ± 0.1 | 6.82 ± 0.68 | 7.44 ± 0.12 |

## Agreement with the AAS study (Whisper large-v3 on the mix, per AAS line span)

| group | n | ρ(our recall, AAS-study Whisper recall) [95% CI] | ρ(our recall, AAS dit_score) | ρ(our line coverage, AAS line_cov) |
|---|---|---|---|---|
| full_en | 16 | +0.97 [+0.85, +1.00] | +0.85 [+0.61, +0.97] | +0.90 [+0.67, +0.96] |
| full_ru | 16 | +0.89 [+0.68, +0.98] | +0.90 [+0.62, +0.99] | +0.95 [+0.81, +1.00] |
| umka_en | 16 | +0.98 [+0.89, +1.00] | +0.86 [+0.56, +0.98] | +0.92 [+0.72, +0.99] |
| umka_ru | 16 | +0.78 [+0.43, +0.93] | +0.67 [+0.11, +0.91] | +0.86 [+0.57, +0.97] |
| all | 64 | +0.90 [+0.80, +0.95] | +0.73 [+0.57, +0.84] | +0.93 [+0.88, +0.95] |

## RU: GigaAM vs Whisper recall on the same clips

n=32; mean gigaam 0.662, whisper 0.639; ρ(gigaam, AAS-study whisper)=+0.76, ρ(our whisper, AAS-study whisper)=+0.78, ρ(gigaam, our whisper)=+0.81

## Agreement with Kirill's ratings (pilot, n = 8 per pack)

### winners

| metric | ρ [95% bootstrap CI] |
|---|---|
| structure.longest_vocal_gap_s | – |
| structure.longest_dead_air_s | +0.19 [-0.51, +0.76] |
| structure.outro_s | – |
| structure.tail_fade_db | +0.51 [+0.36, +0.89] |
| artifacts.clicks | – |
| timbre.hf_hnr_db | – |
| room.decay_ms | – |
| register.f0_p90_midi | – |
| aesthetics.songeval.mean | -0.17 [-0.90, +0.82] |
| aesthetics.audiobox.PQ | -0.33 [-0.96, +0.51] |
| aesthetics.audiobox.CE | -0.35 [-0.93, +0.64] |

### winners-sung

| metric | ρ [95% bootstrap CI] |
|---|---|
| structure.longest_vocal_gap_s | +0.64 [-0.19, +0.99] |
| structure.longest_dead_air_s | +0.35 [-0.40, +0.90] |
| structure.outro_s | +0.54 [-0.27, +0.95] |
| structure.tail_fade_db | +0.64 [-0.09, +0.99] |
| artifacts.clicks | +0.81 [+0.13, +1.00] |
| timbre.hf_hnr_db | +0.55 [-0.26, +0.90] |
| room.decay_ms | -0.51 [-0.91, +0.00] |
| register.f0_p90_midi | +0.24 [-0.67, +0.90] |
| aesthetics.songeval.mean | -0.67 [-0.98, +0.10] |
| aesthetics.audiobox.PQ | -0.61 [-0.97, +0.20] |
| aesthetics.audiobox.CE | -0.51 [-0.87, +0.39] |

## Baseline

| label | intelligibility.word_recall | intelligibility.cer | completeness.skipped_lines | completeness.repeated_lines | melody.pitch_acc_50c | melody.pitch_acc_50c_transp | melody.chroma_acc_50c | melody.transpose_st | melody.onset_f1_100ms | melody.voicing_recall | melody.dtw_acc_transp | melody.dtw_chance_transp | melody.dtw_kappa | structure.longest_vocal_gap_s | structure.longest_dead_air_s | structure.vocal_gap_time_over_1p5s | structure.intro_s | structure.outro_s | structure.trailing_silence_s | structure.tail_fade_db | start.first_vocal_s | start.start_mix_rel_db_30 | start.start_mix_rel_db_40 | start.start_vocal_rel_db_40 | start.start_onset_ratio_30 | register.f0_median_midi | register.f0_p90_midi | room.decay_ms | room.tail_db | room.decay_ms_early | room.decay_ms_late | room.decay_late_minus_early_ms | timbre.hf_hnr_db | timbre.lf_hnr_db | timbre.flatness_4_8k | timbre.peak_ringing_db | timbre.hf_ratio_db | artifacts.clicks | aesthetics.songeval.mean | aesthetics.audiobox.PQ | aesthetics.audiobox.CE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ace_ref_en | 0.826 | 0.14 | 0 | 0 | – | – | – | – | – | – | – | – | – | 25.7 | 14.9 | 29.4 | 39.8 | 3.36 | 3.4 | -46.9 | 39.8 | -15 | -13.4 | -20 | 1.23 | 66.2 | 70.2 | 279 | -13.2 | 150 | 339 | 190 | 5.6 | 26.8 | 0.0681 | 8.35 | -21.9 | 0 | 3.21 | 8.1 | 6.62 |
| ace_ref_ru | 0.74 | 0.09 | 0 | 0 | – | – | – | – | – | – | – | – | – | 2.55 | 3.25 | 7.73 | 45.2 | 9.95 | 8.3 | 0.2 | 45.2 | -11.6 | -11 | -96.8 | 0.972 | 65.2 | 70.2 | 279 | -16 | 279 | 324 | 44.9 | 4.55 | 24.5 | 0.0751 | 6.92 | -23.3 | 1 | 3.6 | 8.11 | 7.38 |
| ace_v2_66s_s105_alt | 0.6 | 0.13 | 1 | 0 | – | – | – | – | – | – | – | – | – | 3.32 | 0.8 | 7.13 | 14.3 | 2.2 | 2.2 | -47.4 | 14.3 | -6.88 | -5.33 | -5.17 | 0.804 | 67.9 | 70.1 | 227 | -15.9 | 180 | 369 | 190 | 7.66 | 23.4 | 0.0423 | 10.7 | -20.1 | 0 | 3.41 | 8.35 | 7.56 |
| ace_v2_72s_s101 | 0.62 | 0.155 | 0 | 0 | – | – | – | – | – | – | – | – | – | 3.33 | 0.55 | 11.1 | 14.2 | 0.56 | 0.6 | -1.5 | 14.2 | -6.94 | -4.15 | -3.92 | 0.792 | 66 | 70.7 | 165 | -19.1 | 105 | 230 | 125 | 5.43 | 24.8 | 0.0637 | 8.08 | -23.3 | 1 | 3.8 | 8.32 | 7.8 |
| ace_v2_72s_s102 | 0.913 | 0.054 | 0 | 0 | – | – | – | – | – | – | – | – | – | 1.69 | 0 | 1.69 | 13.5 | 2.34 | 2.35 | -46.6 | 13.5 | -5.9 | -4.91 | -4.01 | 1.42 | 67.9 | 71.1 | 102 | -23.1 | 132 | 115 | -17.5 | 5.95 | 25.9 | 0.0778 | 7.93 | -24.3 | 0 | 3.37 | 8.3 | 7.72 |
| symbolic_en_S2 | 0.725 | 0.199 | 0 | 0 | 0.87 | 0.87 | 0.87 | 0 | 0.812 | 0.899 | 0.896 | 0.519 | 0.785 | 0.68 | 0.05 | 0 | 7.32 | 12.8 | 3.35 | -146 | 7.32 | -1.54 | -1.32 | -1.43 | 1.6 | 62.1 | 66.1 | 120 | -30.6 | – | 120 | – | 8.68 | 30 | 0.0455 | 11.3 | -22.9 | 0 | 4.33 | 8.07 | 7.51 |
| symbolic_en_s5 | 0.522 | 0.339 | 2 | 0 | 0.84 | 0.84 | 0.84 | 0 | 0.782 | 0.874 | 0.926 | 0.585 | 0.821 | 1.76 | 0 | 1.76 | 13.5 | 23.8 | 4.45 | -34.1 | 13.5 | -2.13 | -1.8 | -2.67 | 1.2 | 64.1 | 68.9 | 64.9 | -30.2 | 39.9 | 89.8 | 49.9 | 9.89 | 32.2 | 0.0336 | 15 | -22.5 | 0 | 4.26 | 8.16 | 7.69 |
| symbolic_ru_S3 | 0.72 | 0.123 | 1 | 0 | 0.865 | 0.865 | 0.865 | 0 | 0.826 | 0.891 | 0.882 | 0.604 | 0.701 | 0.4 | 0.8 | 0 | 7.8 | 13.8 | 2.5 | -30.7 | 7.8 | -1.49 | -1.19 | -1.43 | 1.28 | 64 | 66.2 | 59.9 | -34.5 | – | 59.9 | – | 11.3 | 31.1 | 0.0195 | 13.5 | -20.7 | 1 | 4.26 | 8.19 | 7.65 |
| symbolic_ru_s5 | 0.58 | 0.184 | 1 | 0 | 0.783 | 0.783 | 0.783 | 0 | 0.827 | 0.822 | 0.89 | 0.439 | 0.804 | 2.82 | 0 | 2.82 | 29.1 | 10.1 | 2.9 | -155 | 29.1 | -6.52 | -3.76 | -5.61 | 0.779 | 64 | 71 | 24.9 | -30.4 | 24.9 | 49.9 | 25 | 8.7 | 29.8 | 0.0443 | 12 | -20.4 | 1 | 4.14 | 8.22 | 7.71 |

Gates failed: ace_ref_en: longest_vocal_gap, dead_air, first_vocal, start_level; ace_ref_ru: dead_air, trailing_silence, first_vocal, start_level; ace_v2_66s_s105_alt: no_skipped_line, start_level; ace_v2_72s_s101: start_level; ace_v2_72s_s102: start_level; symbolic_en_S2: metallic_buzz; symbolic_en_s5: intelligibility_en, no_skipped_line, metallic_ringing, metallic_buzz; symbolic_ru_S3: no_skipped_line, metallic_ringing, metallic_buzz; symbolic_ru_s5: no_skipped_line, first_vocal, metallic_ringing, metallic_buzz
