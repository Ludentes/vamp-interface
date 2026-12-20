# Progress: review of fb77fdd (rhythm variety + skeleton singability)

- 2026-12-20: read `git show fb77fdd`, `chord_points`, `skeleton_unsingable`, `validate_rhythm`, `validate_surface`, staged_run `limits`, the two tests, handbook Stage 4/5. Stages run strictly in order (staged_run.run), so the skeleton is fixed before rhythm.
- p1 brute force: skeleton_unsingable vs validate_surface's two skeleton rules, 3000 random lines (all meters, 1-3 chords a bar, rests, melismas), 457 unsingable, 0 mismatches. No false stall, no false pass on the skeleton rules.
- p2 timing: realistic ceiling is 8 chord points (plan <= 4 bars, harmony <= 2 chords a bar); worst constructed 0.058 s, random 3000 lines max 0.1 ms. Not a practical problem.
- p3: rest over the last chord still passes rhythm AND every stage (fixture line 2, "~2 2 2 2 | 3 ~5") when the miss budget is unspent. Commit/handbook claim overstated. Medium.
- p4/p5: equal-run limit makes en line 6 in 3/4 x 2 bars (accepted by validate_plan) impossible to rhythm; proven at 32nd resolution with melismas. Medium.
- p6: saved runs re-validated; commit claim holds (ru_S1, en_S1 surface stall both caught). Rest-skipping vs rest-breaking gives the same run counts on them.
- p7: zero-slack rhythm (one note per chord, < 4 chords) passes the new check, yet 0 of 27000 surfaces pass (leading tone). Low (check models presence rules only).
- p8: equal runs skip rests and count melisma slots. Low / design.
- Test suite: 59 passed. Writing report.
- Report written: exp_output/song_spec/review/subagent-review-rhythm.md. Done.
