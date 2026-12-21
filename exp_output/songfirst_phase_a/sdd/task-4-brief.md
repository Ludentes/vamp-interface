### Task 4: Measurement harness, with SongEval opt-in

**Files:**
- Create: `src/songfirst/measure/` (ported from vamp-interface `scripts/music_eval/`: `audio.py`, `asr.py`,
  `completeness.py`, `evaluate.py`, `gates.py`, `pitch.py`, `spectral.py`, `textnorm.py`, `aesthetics.py`)
- Create: `tests/measure/test_harness.py` (ported from `tests/music_eval/test_music_eval.py`),
  `tests/measure/test_optional_models.py`

**Interfaces:**
- Consumes: `SongConfig.extras` (Task 2).
- Produces:
  - `evaluate(audio: Path, *, lyrics: Path | None, score_midi: Path | None, language: str, extras: dict[str, bool]) -> dict`;
  - `gates.check(result: dict, language: str) -> dict[str, dict]`, where each entry has `value`, `rule`, `tier` and
    `status` in `{"pass", "fail", "skipped"}`;
  - `cache_dir() -> Path`, which is `$SONGFIRST_CACHE` or `~/.cache/songfirst`.
- The gate thresholds and tiers are copied unchanged from `scripts/music_eval/gates.py`.

- [ ] **Step 1: Port the existing tests first,** with only the import paths changed. Run them: expected FAIL (no
  module).
- [ ] **Step 2: Add the failing tests.**
  - `test_songeval_off_by_default`: with `extras={}`, `evaluate` returns no `"songeval"` key and never imports or
    launches SongEval (monkeypatch `aesthetics.songeval` to raise).
  - `test_songeval_on_when_asked`: with `extras={"songeval": True}`, the stubbed `songeval` is called once.
  - `test_missing_metric_is_skipped`: a result without `intelligibility` gets
    `check()["intelligibility_en"]["status"] == "skipped"`.
  - `test_no_home_paths`: no file under `src/songfirst/measure` contains `"/home/"`.
- [ ] **Step 3: Port the code.**
  - Replace every hard-coded path (for example `SONGEVAL_DIR`) with config or env lookups:
    `SONGFIRST_SONGEVAL_DIR` and `SONGFIRST_SEPARATION_MODEL`.
  - Gate SongEval behind `extras["songeval"]`.
  - Add a `"skipped"` status where a metric is absent (today the harness skips silently).
- [ ] **Step 4: Run the whole measure suite.** Expected PASS.
- [ ] **Step 5: Commit and push.**

