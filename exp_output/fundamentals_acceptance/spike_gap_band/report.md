# Report: band only in the gaps (2026-12-23)

Answer: (d), dropouts remain. Jazz with the line 5 fix, K=3, 8 seeds on the shard, harness v1.4.

| Arm | Recall median | Skipped lines, total | Kappa | Mix swing | Takes with a dropout before 64 s | Dropouts, total |
|---|---|---|---|---|---|---|
| V voice only | 0.750 | 3 | 0.685 | 1.09 | 8 of 8 | 27 |
| G band in the gaps | 0.716 | 1 | 0.665 | 1.02 | 5 of 8 | 13 |
| D carved band, no bass | 0.671 | 1 | 0.739 | 1.33 | 3 of 8 | 5 |

Seed-paired recall (exact sign-flip): G−V −0.023 (p 0.34), D−V −0.046 (p 0.19), D−G −0.046 (p 0.42). None is resolved at
8 seeds.

- Letting the band in only between phrases halves the dropouts but does not remove them, and gives no swing. The gated
  guide still has near-silences of its own, where the gate and the band's own rests meet.
- The band under the voice does both jobs best: fewest dropouts and the only swing. Its earlier word cost (−0.07, p 0.03
  against V1) points the same way here but is not resolved.
- V has dropouts in all 8 takes here against 2 of 8 in V1. The guide changed in line 5 and the takes come from the other
  GPU, so the two counts are not directly comparable.
- Counts stop at 64 s: later silences fall in the outro.

Consequence: a voice-only guide is not safe for a song with rests, whatever its word score. The rewritten song gets both
V and D guides, and every take gets a dropout count.
