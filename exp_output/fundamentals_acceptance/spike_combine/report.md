# Spike: combine a voice-guided and a band-guided pass (2026-12-22)

Answers (pre-registered bar in brief.md; paired against V1, seeds 1-8):
- **M (stem mix): (c) swing raised but words lost.** Recall median 0.738 (V1 0.806), paired diff -0.046 (1 better / 6 worse, sign-flip p 0.047), below both the -0.03 and the 0.78 bars. Mix swing 1.375 (V1 1.095), above 1.25. Alignment: lag > 40 ms in some phrases, see below, so drift is a risk (weakly measured).
- **E1 (S=5, 2 voice steps then 3 band steps): (b) words kept, swing not raised.** Recall 0.784, diff -0.022 (p 0.375), passes both word bars. Mix swing 1.048 (bar 1.25): the band steps add no groove.
- **E2 (S=6, 3 voice steps then 2 band steps): (d) neither.** Recall 0.773, diff -0.045 (p 0.031), fails the word bars; mix swing 1.061.
- Control: passed (chain with the voice model on both halves, S=5, seed 2: recall 0.773 vs stored V1 0.773, skipped 0 vs 0).

Tables: `results/table.md` (`scripts/aggregate.py`), paired: `results/paired.md` (`scripts/paired.py`, copy of diagnosis_recall/paired/paired.py with the three arms added; original untouched).

## Medians (seeds 1-8)
| arm | recall | Whisper | skipped | kappa | aas | mix swing | vocal swing |
|---|---|---|---|---|---|---|---|
| V1 (ref, stored) | 0.806 | 0.829 | 0 | 0.722 | 0.893 | 1.095 | 1.161 |
| D2 (ref, stored) | 0.705 | 0.795 | 0 | 0.776 | 0.895 | 1.361 | 1.095 |
| M | 0.738 | 0.806 | 0 | 0.730 | n/a (not an ACE take) | 1.375 | 1.161 (= V1 vocal) |
| E1 S=5 | 0.784 | 0.829 | 0 | 0.723 | 0.891 | 1.048 | 1.278 |
| E2 S=6 | 0.773 | 0.795 | 0 | 0.721 | 0.893 | 1.061 | 1.236 |

Per-seed recall: V1 .795 .773 .818 .818 .841 .818 .773 .705; M .727 .705 .818 .841 .795 .727 .75 .659; E1 .727 .659 .818 .818 .795 .773 .864 .705; E2 .727 .795 .818 .773 .795 .773 .727 .682.
Paired diffs vs V1 (median / mean / better-worse seeds / p): M -0.046 / -0.040 / 1-6 / 0.047; E1 -0.022 / -0.023 / 1-4 / 0.375; E2 -0.045 / -0.031 / 1-6 / 0.031.
Skipped lines: E2 seed 5 has 1, everything else 0. E1 Whisper seed 8 is 0.295 (E2 too), a Whisper-only failure on that seed; GigaAM recall 0.705 / 0.682.

## M alignment (`results/align.json`, `scripts/align_summary.py`, `results/align_summary.txt`)
11 phrases (score notes grouped at the ten 0.3 s line gaps), onset-envelope cross-correlation, +-200 ms search, 8 seeds.
- Brief's measure, V1 vocal vs D2 instrumental: per-seed median lag -40.6 to +11.6 ms (overall median -5.8 ms), but the correlations are low (0.11-0.22) and phrases hit the search edge (max 197 ms); 48 of 88 phrases > 40 ms. A vocal and a band share few onsets, so this number is weak.
- Proxy, V1 vocal vs D2 vocal (the two takes follow the same guide, and the D2 instrumental is in step with the D2 vocal): median |lag| 5.8 ms, per-seed median 0; correlations 0.4-0.67; 17 of 88 phrases > 40 ms, mostly in the 34-44 s section (up to about 150-200 ms on seeds 2, 3, 5, 6, 8); seeds 1 and 7 stay within 29 ms.
- (A third column, mix vs mix, is circular because both mixes contain the same instrumental; ignore it.)
- Verdict: yes, drift is an audible risk (phrases above 40 ms on 7 of 8 seeds by the proxy), concentrated in one section; not listened to.
- Mix level: V1 vocal gain 0.51-0.68 on the V1 vocal to match the D2 vocal RMS over sung windows (D2 vocal-to-band ratio +1.8 to +4.7 dB, seed 6 -2.2 dB); no clipping scaling needed.

## Control
`ctl_v_k3_s2`: `run_cover_chain.py --control --switch 5` (voice model on both samplers). Recall 0.773 = stored V1 seed 2 (0.773), skipped 0. Chaining equals one sampler.

## Method
- `scripts/run_cover_chain.py`: copy of spike_channel_split's `run_cover_split.py` (itself a copy of `scripts/run_cover.py`). Nodes: 20 = AceStepCoverControl on the voice guide (A1 acc-none full, V1's), 21 = AceStepCoverControl on the band guide (D2 acc-texture full); start latent = voice guide encoded, noised at K=3 by `KSamplerAdvanced` 19 (steps 3 to S, add_noise enable, return_with_leftover_noise enable, model 20) then `KSamplerAdvanced` 6 (S to end, add_noise disable, model 21). Refuses when the guides differ in seconds, bpm, keyscale, first_note_s, n_notes, vocal_median, audio frames or sample rate (they pass: 1850 latent frames both). Wrapper `scripts/run_chain.sh CELL S SEEDS [--control]`.
- Settings as the brief (caption jazz_swing, cs 1.0, acute, ts "4", K=3, seeds 1-8, lyrics `data/song_spec/lyrics/umka_jazz.ru.txt`, same as spike_voice_newlyrics). Harness v1.4 via `scripts/score.py`; E takes scored against the voice guide's score MIDI (same as V1); M scored against the same MIDI with `results/batch_m.csv`.
- M: `scripts/make_mix.py`; vocals via `scripts/separate_vocals.py` (copy; Kim vocals_mel_band_roformer) on the V1 takes (`vocals/v1_sN.flac`); D2 vocal and its separator instrumental from spike_carve_bass (`vocals/d2_sN.flac`, `_inst/`). Mixes in `mix/` (git-ignored).
- Swing: mix swing `swing_probe.py` (120 bpm) on takes and mixes; vocal swing `swing_vocal_score.py` on separated vocals with the D2 score MIDI (V1 and E vocals; V1 vocal swing computed here, not stored before). M mix swing equals D2's per seed because the probe on a mix is dominated by the band stem.
- ComfyUI 8244 pid 3538907 under systemd-run MemoryMax=32G --cache-none, stopped by PID. Guides not re-scored (stored: A1 0.75, D2 0.682 recall).

## Concerns
- The pre-registered bars are tight against seed noise: E1 passes only by 0.004 on recall (0.784 vs 0.78) and its paired p is 0.375; E2 at 0.773 would pass with a lax reading. E1 and E2 are not separable on words.
- E1/E2 mix swing ~1.05 is the lowest of any arm: the band steps neither brought the band's groove nor kept the swing of V1 (1.095). The vocal swing rose (1.24-1.28 vs 1.16), which was not asked for and is one probe on a single guide.
- Whether the second node's guide is truly in effect after the model switch was not tested directly (E1 differs from the control on every seed, and ComfyUI unloads a sibling clone before loading the other), no (band, band) chain check was run.
- M's alignment measure per the brief is weak (see above); no listening done.
- Seed 8 Whisper 0.295 on both E arms is a Whisper outlier not seen in GigaAM.
