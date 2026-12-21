# Task 4 report: measurement harness, with SongEval opt-in

Status: DONE. Base f446283, commits b9e36e3 (build) and 8a6b054 (feat). Not pushed.

## What was done

Ported the old `scripts/music_eval/` (asr, audio, completeness, evaluate, gates, pitch, spectral, textnorm,
aesthetics) to `src/songfirst/measure/`, and its test file to `tests/measure/test_harness.py`. Added
`tests/measure/test_optional_models.py`. `uvrun.sh` was not ported.

Interfaces:
- `songfirst.measure.evaluate.evaluate(audio, *, lyrics=None, score_midi=None, language, extras=None, asr=None,
  aesthetics=True) -> dict`. `asr` and `aesthetics` are extra keyword arguments kept from the old harness.
- `songfirst.measure.gates.check(result, language) -> dict[str, dict]`. Each entry has `dimension`, `metric`,
  `value`, `rule`, `tier` and `status` in {pass, fail, skipped}.
- `gates.report(result, language)` returns `{checks, failed, failed_quality, skipped}`, the old `check()` shape plus
  `skipped`. `evaluate()` stores it in `res["gates"]`.
- `songfirst.measure.cache_dir()` (defined in `audio.py`) returns `$SONGFIRST_CACHE`, or `~/.cache/songfirst`, and
  creates it.
- The CLI is kept as `python -m songfirst.measure.evaluate`. `--lang` is now required for a single file, and
  there is a new `--songeval` flag.

## RED/GREEN evidence

- RED: `uv run pytest -q tests/measure` gave `ModuleNotFoundError: No module named 'songfirst.measure'` (2
  collection errors).
- First GREEN run: 45 passed, 1 failed. The failure was a test bug: the fake SongEval clone in
  `test_songeval_command_is_an_argument_list` had no `eval.py`. Fixed in the test, then 46 passed in tests/measure.
- Two mutation checks, each reverted afterwards:
  - With SongEval always run, `test_songeval_off_by_default` fails.
  - With a missing metric dropped instead of marked skipped, `test_missing_metric_is_skipped` fails.
- Full suite: `uv run pytest -q` gave **83 passed** (37 old + 46 new), in the base environment without torch
  (checked: `import torch` fails in .venv).

## Dependency split

- Base `dependencies`: numpy>=2, scipy>=1.13, librosa>=0.11, soundfile>=0.13, mido>=1.3.
  - librosa is base, not only "light" numpy/scipy, because the CPU tests exercise rms, lpc, dtw, stft, onset and
    pyin. It pulls numba.
  - mido is needed for `read_midi_notes`.
- `models` extra: torch>=2.6, torchaudio>=2.6, torchcrepe, faster-whisper, audio-separator, audiobox-aesthetics, and
  `gigaam @ git+https://github.com/salute-developers/GigaAM@323ca69...`.
  - GigaAM comes from git because the PyPI `gigaam` 0.1.0 is old and pins torch<=2.5.1.
  - The git source needs `[tool.hatch.metadata] allow-direct-references = true`. A direct reference cannot be
    uploaded to PyPI, so revisit this before any PyPI release.
- **New `songeval` extra** (my call; it departs from "SongEval's deps into models"): muq==0.1.0,
  hydra-core 1.3, safetensors, transformers 4.46.*, torch, torchaudio. It is separate so the default `models`
  install pulls nothing that exists only for the non-commercial scorer. Fold it into `models` if you prefer.
- The lock resolves all extras together (119 packages; torch resolved to 2.16.0). **The extras were locked but not
  installed or run** (multi-GB GPU wheels). Whether transformers 4.46 and muq work with torch 2.16 is untested.
- Every heavy import is lazy:
  - audio_separator: inside `_separator`, which re-raises a clear "needs the `models` extra" ImportError.
  - faster_whisper and gigaam: inside the backends.
  - torch and torchcrepe: inside `f0_track`, which falls back to librosa pYIN as before.
  - torch and audiobox: inside `audiobox()`.

## Dropped or changed behaviour vs the old harness

- **Paths**:
  - `REPO`, `MUSIC_EVAL_CACHE` and `exp_output/...` are gone; the cache is `cache_dir()`.
  - Separation: `MODEL_SRC` (a ComfyUI folder) is replaced by `$SONGFIRST_SEPARATION_MODEL`. If it is set, the
    .ckpt and .yaml are symlinked from there (it is an error if they are missing, and a stale symlink is
    re-pointed). If it is unset, audio-separator downloads the model into `cache_dir()/models`.
- **SongEval**:
  - Gated behind `extras["songeval"]`; it was always on before.
  - The clone comes from `$SONGFIRST_SONGEVAL_DIR`. When it is unset or has no eval.py, the result is
    `{"error": ...}`, not a crash.
  - It now runs as `[sys.executable, "eval.py", ...]` from the clone, not as a nested `uv run --isolated --with ...`
    (the constraints forbid `--with` one-offs). `_child_env` now drops only PYTHONPATH.
  - Old test `test_review9_child_env_isolated` asserted `--isolated` in both commands. I replaced it with
    `test_review9_child_env_drops_pythonpath`.
- **Audiobox**: runs in-process from the `models` extra instead of a `uv run --with audiobox_aesthetics`
  subprocess. Any exception, including ImportError, is recorded as `{"error": ...}`, as before. It still runs by
  default (CC BY 4.0, commercial use allowed); `aesthetics=False` / `--no-aesthetics` turns it off.
- **AAS lookup dropped** (`aesthetics.aas_lookup` read `exp_output/ace_aas/aas/<stem>.json` from the old repo).
  `res["dims"]["aesthetics"]["aas"]` no longer appears. If Task 6 wants AAS numbers, pass them in from the
  generation step.
- **Score formats**: `score_midi` takes .mid/.midi only. The old music21 path for ABC and MusicXML is dropped (no
  music21 dependency), and other suffixes raise ValueError.
- **Gates**:
  - `check()` signature and return shape changed per the brief: it was `check(res) -> {checks, failed,
    failed_quality}` with a `pass: bool` field; it is now `check(result, language) -> {name: {..., status}}`.
  - An absent metric now gets `status: "skipped"` and value None; before, it was silently left out. Non-numeric
    values (and bools) are also skipped, where the old code would have crashed comparing them.
  - Gates for another language are still left out, not skipped.
  - Thresholds and tiers are byte-for-byte the same.
  - The 3 old gate tests now call `G.report(res, lang)` instead of `G.check(res)`. The assertions are unchanged.
- **ASR**:
  - A backend whose package is missing (ImportError) is recorded as
    `res["dims"]["intelligibility"]["asr"][b] = {"error": ...}`, and the next backend becomes primary. Before,
    evaluate crashed.
  - If no backend runs, intelligibility and completeness are absent, so their gates are skipped. This covers the
    review focus "no GigaAM".
- **Outputs**:
  - `flatten()` gate columns hold the status string, not a bool. `summary_md` shows a "Skipped" line and prints
    only the file *name* (it printed the full path).
  - The default batch out-dir is `measure_out`.
  - `VERSION` is "1.5", so stored results from 1.4 are recomputed in batch mode.
- **Scrub**:
  - The gates.py listener reference and the spectral.py reverb quote are reworded to "a listener".
  - The separation-model author's name is removed.
  - Comments citing old repo docs, probes and paths keep the facts without the links. "review finding N" became
    "code-review finding N", since the findings doc is not in this repo.
  - The test refrain word was replaced with "olala", and the Russian hallucination test phrase now uses a generic
    credit line.
  - **Two hallucination markers were removed** because they are real people's subtitle-credit handles: "dimatorzok"
    and a Russian full name. See Concerns.
- `uvrun.sh` is not ported.

## Skipped tests

None. No `importorskip` was needed. Model-dependent parts are stubbed:
- `separate` is monkeypatched.
- `f0_track` is monkeypatched.
- `audiobox`/`songeval` are monkeypatched.
- `subprocess.run` is monkeypatched in the SongEval tests.
- The ASR backends in `A.BACKENDS` are swapped.

## Files

- src/songfirst/measure/{__init__,aesthetics,asr,audio,completeness,evaluate,gates,pitch,spectral,textnorm}.py
- tests/measure/test_harness.py (port, 37 tests)
- tests/measure/test_optional_models.py (9 new tests):
  - songeval off/on;
  - missing metric skipped;
  - no home paths;
  - cache_dir env/default;
  - SongEval without a clone;
  - the SongEval command is an argument list with a spaced cwd;
  - a missing ASR backend falls back;
  - all backends missing means intelligibility is skipped.
- pyproject.toml, uv.lock

## Concerns

- **Hallucination recall loss.** Whisper sometimes emits a subtitle-credit handle *alone*, without "субтитр" or
  "корректор". With the two person-named markers removed, such a clip is no longer dropped and can cost a little
  word recall. A fix that names nobody would be a pattern or a config-supplied marker list (e.g. from
  `~/.config/songfirst/config.toml`).
- The models/songeval extras have never been installed. Task 6's doctor or a first GPU run should do
  `uv sync --extra models` and one real `evaluate`. That first run could hit:
  - transformers 4.46 against torch 2.16;
  - audio-separator's current API (`model_instance.output_dir`), last used with 0.39; the lock may pick 0.49.
- I chose the separate `songeval` extra myself, departing from the brief's wording; it needs the controller's
  ruling.
- `evaluate(language=...)` is typed `str` but batch mode passes None when the CSV has no lang. That works:
  language gates are left out and ASR is skipped.

## Fix round after review (commit 5effd37)

- **Important: batch reuse ignored extras.** `inputs_key(..., extras)` now carries `"extras"`, the sorted names of
  the extras that are on, and `evaluate()` stores that key. With `--songeval`, a run no longer reuses a result made
  without SongEval, and a run without it no longer reuses one made with it.
  - New `drop_disabled(res, extras)` removes `dims.aesthetics.songeval` when SongEval is off. It runs before every
    flatten in batch mode, and on the `--refresh` path before the JSON is rewritten, including with
    `--no-aesthetics`, which keeps the old aesthetics dict.
  - Tests:
    - `test_review3_batch_reuse_keys_on_extras` (unit test of the key);
    - `test_batch_songeval_on_then_off_recomputes_and_drops_it`;
    - `test_batch_songeval_off_then_on_recomputes_and_adds_it`;
    - `test_batch_refresh_without_aesthetics_never_keeps_songeval`;
    - `test_batch_stored_result_with_stray_songeval_is_cleaned`, which plants a SongEval score in a JSON whose key
      says SongEval was off.
  - The batch tests run the real `main()` with `evaluate` stubbed. They keep the real key and the real aesthetics
    gating, and stub `AE.audiobox` and `AE.songeval`.
  - Mutation check: with the `drop_disabled` calls removed, only the planted-JSON test fails. The key change alone
    covers the other paths.
- **Minor: batch rows without lang.** Batch mode now checks every row before it starts. A row whose lang is not
  en/ru stops it with `ap.error` naming the CSV line and label. Test: `test_batch_row_without_lang_is_refused`.
- **Minor: `cache_dir()` now applies `expanduser()`** to `$SONGFIRST_CACHE`. It is covered in
  `test_cache_dir_env_and_default` with `~/songs cache`.
- RED: 6 new or extended tests failed before the fix. GREEN: tests/measure 52 passed; full suite **89 passed**.
- Limitation: on plain reuse (no `--refresh`), the stray score is dropped from results.csv and from the in-memory
  result but not from the JSON on disk. Only `--refresh` rewrites it. That case is reachable only by
  hand-editing, since the key differs otherwise.
