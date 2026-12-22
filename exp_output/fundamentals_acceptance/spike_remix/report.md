# Spike: vocal-forward remix of the carved-band (D2) jazz takes (2026-12-22)

Answer: **(b), weak.** Recall rises a little with vocal level but stays below V1; the rise is inside seed noise. Control passed.

| arm | recall | Whisper | skipped (median / total) | kappa | mix swing |
|---|---|---|---|---|---|
| V1 (stored) | 0.806 | 0.829 | 0 | 0.722 | 1.095 |
| D2 (stored) | 0.705 | 0.795 | 0 | 0.776 | 1.361 |
| R0 D2 remix 0 dB | 0.728 | 0.841 | 0 / 6 | 0.786 | 1.361 |
| R4 +4 dB | 0.784 | 0.852 | 0 / 6 | 0.785 | 1.353 |
| R8 +8 dB | 0.762 | 0.852 | 0 / 6 | 0.786 | 1.366 |
| M4 V1 vocal +4 | 0.738 | 0.818 | 0 / 0 | 0.726 | 1.343 |

Per-seed recall s1-s8: R0 .773 .568 .795 .75 .705 .568 .773 .636; R4 .795 .477 .795 .795 .773 .568 .795 .659; R8 .818 .477 .818 .773 .75 .568 .773 .659; M4 .727 .705 .795 .841 .818 .727 .75 .682.

Paired diffs (median / mean / better-worse / sign-flip p), tables in results/paired.md:
- vs V1: R0 -0.068 / -0.097 / 0-7 / 0.016; R4 -0.034 / -0.085 / 1-6 / 0.031; R8 -0.045 / -0.088 / 1-5 / 0.062; M4 -0.023 / -0.037 / 1-7 / 0.047.
- vs D2: R0 +0.000 / +0.003 / 3-3 / 0.906; R4 +0.011 / +0.014 / 4-3 / 0.562; R8 +0.023 / +0.011 / 5-2 / 0.562; M4 +0.068 / +0.062 / 5-2 / 0.109.

Control (R0 vs stored D2): per-seed-median 0.728 vs 0.705 (diff 0.023 < 0.03), paired median diff 0.000: passed. Swing equals D2 (1.361 vs 1.361).

Reading: no arm reaches the V1 bar (R4 -0.034, just outside -0.03) and the R4/R8 gains over D2 are not significant (p 0.56). Swing stays at 1.35 in all remixes (>= 1.25). The words lost in the band take are mostly NOT recovered by raising the vocal: seeds 2, 6, 8 keep their skipped lines (3, 2, 1) in every R arm, so those are ACE singing failures, not masking. M4 (V1's own vocal) with +4 dB gets 0.738, same as M in spike_combine (0.738) with no gain from the extra 4 dB; it is the only arm with 0 skipped lines. R8 is no better than R4 (over-forward). Whisper rises more (0.84-0.85 vs 0.795) than GigaAM recall, i.e. some masking effect on ASR only.

## Method
scripts/make_remix.py: vocal = spike_carve_bass/vocals/d2_sN.flac, instrumental = vocals/_inst/d2_sN.flac (as spike_combine), gain on vocal, mix scaled to the D2 take's peak. M4: V1 vocal (spike_combine/vocals/v1_sN.flac) at spike_combine's M gain (RMS match to D2 vocal over sung windows) +4 dB. Harness v1.4 via uvrun.sh, lyrics umka_jazz.ru.txt; R arms scored against the D2 score MIDI (as stored D2), M4 against the V1 score MIDI (as M). Swing: scripts/swing_probe.py 120. results/levels.json holds vocal-to-band levels (D2's own: -2.2 to +4.7 dB, so R4 = +1.8..+8.9 dB).

## Concerns
- Pre-registered (a) fails on recall only by 0.004; R4 median -0.034 vs -0.03, seed noise is larger than that. Gains over D2 not significant.
- Seeds 2/6/8 dominate the gap; skipped lines there are not mixing-fixable.
- Mix swing probe is dominated by the band; it cannot show a vocal-swing effect.
- Separator leakage (vocal bleed in the instrumental) means "+4 dB" is relative to a imperfectly separated pair; no listening done.
