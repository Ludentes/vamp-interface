# Progress 2 (review of fixes bfada0d..e33b230)
- start: read findings, fix report, diff
- suite: 505 passed (with pedalboard/pyloudnorm); style_regression: identical; snapshot/style_regression.py/abc_native.py no diff
- first-round probes on e33b230: 11 pass, 1 fails by design (ValueError not KeyError)
- min_pushes timing: real lyrics < 0.15 s/line; dense 20+ syllable lines 9-28 s per line (3-6x uncapped) -> Low perf finding, probe written
- score_spec cadence: minor key + major tonic scores 0 while validator accepts -> Low finding, probe written
- remaining fixes traced and found correct; findings2.md written
