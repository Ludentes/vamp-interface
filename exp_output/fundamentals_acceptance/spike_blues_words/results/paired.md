| arm | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | median | Whisper median | skipped median | kappa median | aas median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0 shard baseline (ref) | 0.41 | 0.54 | 0.48 | 0.41 | 0.45 | 0.59 | 0.57 | 0.55 | 0.509 | 0.545 | 2.0 | 0.51 | 0.885 |
| FAST guide 1.5x | 0.75 | 0.80 | 0.71 | 0.55 | 0.73 | 0.61 | 0.79 | 0.77 | 0.741 | 0.696 | 0.0 | 0.36 | 0.946 |
| CAP neutral caption | 0.43 | 0.57 | 0.50 | 0.36 | 0.50 | 0.55 | 0.61 | 0.48 | 0.500 | 0.518 | 2.0 | 0.56 | 0.908 |
| local vocal-only (thin_band) | 0.39 | 0.48 | 0.46 | 0.36 | 0.52 | 0.55 | 0.55 | 0.50 | 0.491 | 0.527 | 2.0 | 0.48 | 0.901 |

Paired against the shard baseline (arm - b0, per seed)

| arm | median diff | mean diff | arm better / worse | sign-flip p |
|---|---|---|---|---|
| FAST guide 1.5x | +0.224 | +0.214 | 8 / 0 | 0.008 |
| CAP neutral caption | +0.018 | +0.000 | 5 / 3 | 1.000 |
| local vocal-only (thin_band) | -0.026 | -0.022 | 1 / 7 | 0.219 |
