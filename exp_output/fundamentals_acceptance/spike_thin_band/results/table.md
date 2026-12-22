| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) | cover swing probe (mix) | vocal swing (score-guided, separated vocal) |
|---|---|---|---|---|---|---|---|---|
| baseline jazz (stored, band) | 0.682 / 0 | 0.091 (0.02-0.43) | 0.091 / 0.091 | 6.0 | 0.75 | 0.588 | 1.45 | 1.164 |
| A1 vocal-only (jazz spike) | 0.75 / 0 | 0.818 (0.68-0.84) | 0.818 / 0.818 | 0.0 | 0.712 | 0.888 | 1.084 | 1.172 |
| A3 vocal-only straight (jazz spike) | 0.795 / 0 | 0.806 (0.70-0.91) | 0.806 / 0.795 | 0.0 | 0.753 | 0.888 | 1.048 | 0.851 |
| B1 bass + kit | 0.682 / 0 | 0.194 (0.09-0.41) | 0.194 / 0.205 | 5.0 | 0.776 | 0.746 | 1.15 | 1.101 |
| B2 kit only | 0.705 / 0 | 0.306 (0.18-0.57) | 0.306 / 0.33 | 3.5 | 0.749 | 0.821 | 1.232 | 1.089 |
| B3 full band -12 dB | 0.682 / 0 | 0.637 (0.55-0.73) | 0.637 / 0.614 | 1.0 | 0.784 | 0.841 | 1.263 | 1.081 |

per-seed recall:
b1 [0.182, 0.091, 0.295, 0.409, 0.182, 0.386, 0.205, 0.136]
b2 [0.295, 0.182, 0.568, 0.455, 0.318, 0.25, 0.25, 0.5]
b3 [0.614, 0.545, 0.705, 0.705, 0.727, 0.545, 0.659, 0.545]

per-seed vocal swing:
base [1.176, 1.153, 1.34, 0.904, 1.119, 1.099, 1.328, 1.178]
a1 [1.371, 1.009, 1.172, 1.155, 1.172, 1.253, 1.442, 1.131]
a3 [0.836, 1.11, 0.723, 0.79, 0.852, 0.899, 0.85, 0.944]
b1 [1.219, 1.135, 0.895, 1.142, 1.053, 1.038, 1.066, 1.142]
b2 [1.193, 1.219, 0.963, 0.911, 1.065, 1.057, 1.112, 1.217]
b3 [1.256, 1.057, 0.996, 1.184, 1.016, 1.033, 1.104, 1.104]

guide swing probe (mix): {'guide_b1': 1.389, 'guide_b2': 1.389, 'guide_b3': 1.389, 'guide_a1': 0.973, 'guide_a2': 0.955, 'guide_a3': 0.87}

BLUES (K=3, `--acc none` vs baseline texture)
| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) |
|---|---|---|---|---|---|---|
| baseline blues (stored, band) | 0.5 / 2 | 0.304 (0.21-0.41) | 0.304 / 0.295 | 4.5 | 0.674 | 0.767 |
| blues vocal-only (`--acc none`) | 0.554 / 2 | 0.491 (0.36-0.55) | 0.491 / 0.527 | 2.0 | 0.482 | 0.901 |
per-seed blues vocal-only [0.393, 0.482, 0.464, 0.357, 0.518, 0.554, 0.554, 0.5]
