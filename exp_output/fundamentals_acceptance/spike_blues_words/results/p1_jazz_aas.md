## jazz: ACE alignment per line (median over 8 seeds) vs GigaAM windowed coverage

| line | ACE coverage | path frames | path conf | mean peak | ACE start-end (median) | ASR cov (GigaAM) |
|---|---|---|---|---|---|---|
| 1 | 0.81 | 98 | 0.36 | 0.57 | 0.2-9.7 | 0.56 |
| 2 | 0.91 | 76 | 0.38 | 0.65 | 9.8-17.8 | 1.00 |
| 3 | 0.93 | 97 | 0.35 | 0.59 | 18.1-25.7 | 1.00 |
| 4 | 0.85 | 97 | 0.30 | 0.55 | 26.0-33.6 | 0.90 |
| 5 | 0.80 | 100 | 0.35 | 0.66 | 34.1-41.9 | 1.00 |
| 6 | 1.00 | 53 | 0.42 | 0.76 | 42.1-50.0 | 1.00 |
| 7 | 0.92 | 89 | 0.39 | 0.62 | 50.1-57.4 | 0.86 |
| 8 | 1.00 | 82 | 0.50 | 0.78 | 57.8-65.2 | 0.70 |
corr(ACE coverage, ASR line coverage) over 64 line-takes: 0.27
corr(path_frames, ASR line coverage) over 64 line-takes: -0.33
corr(path_conf, ASR line coverage) over 64 line-takes: 0.04
corr(mean_peak, ASR line coverage) over 64 line-takes: 0.24

mean ASR coverage when path_frames < 20: nan (n=0); >= 20: 0.84 (n=64)
