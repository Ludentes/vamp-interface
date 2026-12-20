# Progress: review of 28d9de6 (staged.py, staged_run.py)

- Read staged.py, staged_run.py, compose.py, lyrics.py, handbook, tests. Staged tests pass (5/5).
- p01: facts() on real EN/RU lyrics. EN lines have no end punctuation at all (comma rule inert for EN);
  RU stresses/function words/punct look right. similar_lines forces RU line 3 (verse) and 5 (chorus) to share a melody.
- p02: surface skeleton window bar/4 != beat in 2/4, 3/4, 6/8 (confirmed false positive in 3/4).
- p03: same-group rhythm/pitch comparison is raw text ('|', '2.0', enharmonics) -> false violations.
- p04: melisma after a rest passes rhythm; line-opening '~ _' gets glued to the previous line's syllable by the scorer.
- p05: runner shows the rejected answer as a FIXED earlier stage in retry prompts (stale artifact).
- p06/p07: key 'A minor'/'Gx' pass plan, read as major; ABC parse fails downstream. midi(Cb4)=71, midi(B#3)=48.
- p08: leading-tone rule fires on G-B-G over V (no V->I context).
- p09: rests at chord onsets excuse skeleton notes entirely (all stages pass with skeleton never sung).
- p10: plan accepts bar counts that make rhythm unsatisfiable (RU, 3/4 x 2 bars etc.); forced verse/chorus share.
- p11: climax tie fails. p12: assemble round trip clean (RU/EN, 6/8 3/4 4/4, Ebm F#m Bb, ties, melismas, rests).
- p13: facts() end_punct misaligns on indented comments/headers or punctuation-only lines.
- p14: chord vocabulary (no 9/13/add9/M7), quality-blind roles (Gm as dominant, slash chords as PAC).
- p15: parse_json fragile (```JSON, one-line fence, trailing example); quota exit 75 -> process exit 1; RuntimeError escapes without log.json.
- p16: A' has no rhythm/surface constraint. p17: Style values not in brief/messages; many rules hard-coded.
- p18: brief is 0-based, violations 1-based.
- Report written: exp_output/song_spec/review/subagent-review-staged.md (3 High, 10 Medium, 8 Low).
- Noted concurrent uncommitted edit to staged.py (same-group checks); line numbers are for 28d9de6.
