# Composer fundamentals design: report

Spec: `docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md` (classification: architectural).

Design probes (read-only against production code, CPU, `.venv-music`, music21 10.5.2):
- `probes/d1_chordsymbol_coverage.py` / `.json`: music21 `ChordSymbol` vs our lead-sheet grammar: 60/110 agree,
  12 differ, 38 raise; `Bb7` -> B7 silently. Our grammar stays (ruling), emitting spelled music21 chords.
- `probes/d2_meter_weights.py` / `.json`: `Spec.metric_weight`, `styles.weight` and music21 weights per meter at
  every sixteenth. Ours and music21's `beatStrength` are rank-equivalent on the old meters, different scales;
  the two of ours disagree only below the validators' thresholds.
- `probes/d3_guard_baseline.py` / `.json`: today's verdicts on Umka v3 drafts, electro-swing drafts and staged sets
  (all drafts pass every gate; electro sets and v3 final sets pass every stage).
- `probes/d4_applied_target_and_modes.py` / `.json`: the applied-target mechanism (chord read in the next chord's
  key), its two traps (figure noise, diatonic triads reading as V), modal Roman numerals, metre-table cost.

Baseline test run: 515 passed in 53 s.

Nothing written outside the commit except pytest caches. No web pages fetched.
