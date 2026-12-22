## blues: ACE alignment per line (median over 8 seeds) vs GigaAM windowed coverage

| line | ACE coverage | path frames | path conf | mean peak | ACE start-end (median) | ASR cov (GigaAM) |
|---|---|---|---|---|---|---|
| 1 | 0.82 | 2 | 0.01 | 0.31 | 0.2-30.4 | 0.07 |
| 2 | 0.82 | 40 | 0.23 | 0.33 | 30.4-35.4 | 0.07 |
| 3 | 0.94 | 186 | 0.21 | 0.54 | 35.6-50.8 | 1.00 |
| 4 | 0.86 | 56 | 0.13 | 0.22 | 51.3-63.8 | 0.64 |
| 5 | 0.89 | 94 | 0.22 | 0.43 | 65.2-83.9 | 0.57 |
| 6 | 0.88 | 178 | 0.18 | 0.44 | 84.1-99.9 | 0.67 |
| 7 | 1.00 | 145 | 0.16 | 0.39 | 100.4-115.2 | 1.00 |
| 8 | 1.00 | 148 | 0.26 | 0.58 | 115.4-131.2 | 1.00 |
| 9 | 1.00 | 170 | 0.31 | 0.69 | 131.5-146.3 | 1.00 |
corr(ACE coverage, ASR line coverage) over 72 line-takes: 0.73
corr(path_frames, ASR line coverage) over 72 line-takes: 0.79
corr(path_conf, ASR line coverage) over 72 line-takes: 0.46
corr(mean_peak, ASR line coverage) over 72 line-takes: 0.66

mean ASR coverage when path_frames < 20: 0.16 (n=8); >= 20: 0.74 (n=64)
