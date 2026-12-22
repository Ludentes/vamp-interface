| arm | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | median | Whisper median | skipped median | kappa median | aas median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0 shard baseline (ref) | 0.41 | 0.54 | 0.48 | 0.41 | 0.45 | 0.59 | 0.57 | 0.55 | 0.509 | 0.545 | 2.0 | 0.51 | 0.885 |
| FAST guide x1.5 (stretch) | 0.75 | 0.80 | 0.71 | 0.55 | 0.73 | 0.61 | 0.79 | 0.77 | 0.741 | 0.696 | 0.0 | 0.36 | 0.946 |
| T90 (re-drafted 90 bpm) | 0.68 | 0.70 | 0.71 | 0.68 | 0.61 | 0.75 | 0.64 | 0.80 | 0.688 | 0.634 | 1.0 | 0.56 | 0.946 |
| T76 (re-drafted 76 bpm) | 0.54 | 0.59 | 0.57 | 0.59 | 0.70 | 0.68 | 0.55 | 0.66 | 0.589 | 0.535 | 2.0 | 0.49 | 0.879 |

Paired against b0 shard baseline (ref) (arm - ref, per seed)

| arm | median diff | mean diff | arm better / worse | sign-flip p |
|---|---|---|---|---|
| FAST guide x1.5 (stretch) | +0.224 | +0.214 | 8 / 0 | 0.008 |
| T90 (re-drafted 90 bpm) | +0.197 | +0.197 | 8 / 0 | 0.008 |
| T76 (re-drafted 76 bpm) | +0.099 | +0.109 | 7 / 1 | 0.016 |

Paired against FAST guide x1.5 (stretch) (arm - ref, per seed)

| arm | median diff | mean diff | arm better / worse | sign-flip p |
|---|---|---|---|---|
| T90 (re-drafted 90 bpm) | -0.035 | -0.018 | 3 / 4 | 0.703 |
| T76 (re-drafted 76 bpm) | -0.125 | -0.105 | 2 / 6 | 0.055 |
