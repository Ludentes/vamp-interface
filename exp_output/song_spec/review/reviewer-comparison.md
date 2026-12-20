# Reviewer comparison: Claude subagent vs Kimi K3.1 Pro on the same code (499e8d2)

Same brief (Kimi's asked for code-path verification instead of running repros, because its agent is read-only).

| | Claude subagent (general-purpose) | Kimi K3.1 Pro, office key, `--via kimi` read-only |
|---|---|---|
| Wall time | ~7 min (412 s) | ~11.5 min (688 s) |
| Findings | 11 groups (F1–F11) + 3 plausible | 21 + 3 plausible |
| Evidence | 17 runnable repro scripts, measured effect on results (r16: winners unchanged, pool deltas) | Failing inputs described, code paths quoted; nothing run |
| High bug (bar_at downbeats) | found, measured impact | found |
| Found by both | bar_at; sharps in compose; G1 line breaks; G5 cross-line leaps; harmonic_rhythm intro chords; cadence empty sections; aligner proxy not scorer-optimal; stress_fit tie rule; leap_recovery threshold; development per-phrase max; compare onset F1 not D.1; compare crash on parse failures; key changes ignored; G4 pre-chord notes; calibration on Silent Night only; trivial self-similarity test | |
| Only the subagent | cadence counting intro pickups; m(maj7) read as major; punctuation-only lyric line; triplet truncation and 3-way chord splits in compose; stale corrupt docstring; overlapping result files double-counted; measured 18 calibration non-drops on YuE2 drafts | |
| Only Kimi | | G1 skips the dictionary check and an unmarked word crashes text_scores; G5 misses a single over-long note; chord_tone_fit judges a held note only under its onset chord; 4/8-type beat length; broken sidecar aborts the batch; aligner melisma cap K=8; render truncates a final chord; seconds_mean over failed drafts; selection test never exercises harmony/rhythm stages; displace is an onset shift, not a token shift; syncopation denominator; half-cadence credit not in the design |

Verdict: both found the high bug. The subagent gave stronger evidence (runnable repros, measured impact on the published numbers); Kimi read more widely and found more distinct issues, about ten of them real and fixed in 65da0f0. They complement each other; neither alone found everything.
