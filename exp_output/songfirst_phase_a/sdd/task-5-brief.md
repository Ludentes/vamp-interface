### Task 5: Probes and ranking

**Files:**
- Create: `src/songfirst/measure/probes/{pitch_motion,guide_leak,note_register,line_melody}.py` (ported from the
  `probes/` folders in vamp-interface's `exp_output/ace_en_cover/` and from
  `docs/research/sources/2026-12-21-guide-voice/probe/`)
- Create: `src/songfirst/pick.py` (from `exp_output/ace_en_cover/scripts/picks.py`)
- Create: `tests/measure/test_probes.py`, `tests/test_pick.py`

**Interfaces:**
- Produces:
  - `pitch_motion(vocal: Path) -> dict` with `in_note_cents_median: float` and `held_vibrato_share: float`;
  - `guide_leak(take: Path, guide: Path) -> dict` with `mix_sim`, `vocal_sim` and `vocal_mfcc_dist_to_guide`;
  - `rank(takes: list[dict]) -> list[dict]`, best first.
- The ranking rule, in order:
  1. no skipped line;
  2. fewest failed validated gates;
  3. kappa ≥ 0.5;
  4. fewest failed provisional gates;
  5. higher kappa;
  6. higher recall.

- [ ] **Step 1: Write the failing tests.**
  - `test_rank_order`: six hand-made take dicts, each differing in one criterion, come back in rule order.
  - `test_flat_sine_has_no_motion`: a synthetic 1 s 440 Hz sine gives `in_note_cents_median < 2`.
  - `test_vibrato_sine_detected`: a 5.5 Hz ±50-cent vibrato sine gives `held_vibrato_share > 0.9`.
- [ ] **Step 2: Run them.** Expected FAIL.
- [ ] **Step 3: Port the probes and `rank`.**
- [ ] **Step 4: Run them.** Expected PASS.
- [ ] **Step 5: Commit and push.**

