# Final whole-branch review: phase-a (66e5516..d6804fe)

Reviewer: final whole-branch code reviewer (read-only, one pass over code, two skim passes over licence cards and uv.lock).

## Verdict

Needs fixes: one Important, small. Everything else is ready to merge.

Checked: `uv run pytest -q` here, 113 passed in 12.5 s. GitHub Actions `tests` on ubuntu-latest is green for every
phase-a push (`uv sync` + `uv run pytest`, no extras; librosa, pYIN, soundfile and mido in base deps install from
wheels). Personal-data scan (`/home/`, the old example song in both spellings, user and host names, LAN IPs, key
patterns) over the tree at d6804fe and over all 15 commit messages: clean. The only `/home/` hit is the test that
forbids it. Licence-required third-party credits (Salamander) are present, as the T7 ruling allows.

Interfaces line up: `SongConfig.extras` (dict[str,bool]) -> `evaluate(extras=)` -> `inputs_key`/`drop_disabled`;
`gates.check` statuses `pass|fail|skipped` -> `take_row` counts only `fail` -> `rank` (order matches concepts.md and
picks.py); doctor's LLM env names match `llm._env`; doctor node names match the ruling and the songfirst-comfyui
decision.

## Critical

None.

## Important

- `src/songfirst/cli.py:56` and `cli.py:104`: `songfirst score` on a base install (no `models` extra) dies with a raw
  traceback: `audio.py:63` raises `ImportError("vocal separation needs the models extra ...")` and `main` catches only
  `ConfigError`/`CliError`. Reproduced on a 1 s WAV. A non-MIDI `--score` does the same with `ValueError`
  (`evaluate.py:47`). Score is one of the three commands that exist today, so a maker's first run ends in a stack
  trace. Fix: in `cmd_score` turn `ImportError` and `ValueError` from `evaluate` into `CliError` (the message is
  already a good one-liner); add one CLI test with `evaluate` stubbed to raise `ImportError`.

## Minor (may wait for Phase B)

- `cli.py:59` serialises with `default=str`, while `evaluate.py` has `_np` for the same job: two helpers, and numpy
  scalars that are not float/int subclasses (e.g. float32) land in score JSON as strings. Use `evaluate._np`.
- `cli.py:52-53`: `score` leaves JSONs of takes that were deleted since the last run in `<workdir>/score`, and `pick`
  ranks them. Clear stale JSONs, or have `pick` rank only labels present in `results.csv`.
- `cli.py:55-61`: one bad take aborts the whole `score` run (the batch path in evaluate.py keeps going).
- `pitch.py:42-44`: the pYIN fallback is not recorded in the result nor in `inputs_key` (`evaluate.py:80`); gates were
  calibrated on crepe. Record `f0_method` in `dims.register` or the result.
- `doctor.py:77-81`: checks faster_whisper and gigaam only; `score` also needs audio-separator, torchcrepe and
  audiobox_aesthetics. Same extra, so low risk.
- `docs/backlog.md:7-12`: the GPL question is still written as open ("would be released here under Apache-2.0 ... in
  `comfyui/`") with "Decided" appended; move it to decisions.md or rewrite as resolved.
- `GUIDE.md` is a stub, yet the T2/T4 rulings say the `models`/`songeval` install steps are "documented in GUIDE";
  add the two `uv sync --extra` lines (README "What exists today" would do) before anyone outside reads it.
- `config.py:100-102`: unknown `[extras]` keys are accepted silently (a typo like `song_eval` fails safe: off).

## Parked minors from the ledger: triage

- Must fix before merge: T2 whitespace-only `name` accepted (`config.py:63`). It becomes the workdir folder name
  (`songs/   `); one `name.strip()` check.
- May wait: T2 wrong-type name/lyrics worded "is required"; T3 BOM test, `read(2000)`, "not JSON" label, trailing
  ": " (a scheme-less base URL now reports URLError after retries, checked); T4 hand-edited stray songeval on plain
  reuse, test name at test_harness.py:311, unused `calls`; T5 `test_rank_tolerates_none_lists` asserts length only.

## Declined to judge

- Real-model paths (separation, ASR, crepe, audiobox, SongEval subprocess): need the extras, deferred to the Phase
  B/C clean-machine run by ruling.
- Doctor red for a maker who only scores (LLM, ComfyUI, checkpoint required): accepted by the T6 ruling.
- Correctness of licence verdicts in THIRD_PARTY.md against the saved texts: T7's reviewed scope; skimmed only.
- `~/.config/songfirst/config.toml` absent: deferred by the T6 ruling (env vars only in Phase A).

## Re-review of the fix wave (d6804fe..e87f63e, commits cabe590 + e87f63e)

Read-only, tests not re-run (controller reports 122/122).

- (1) score ImportError/ValueError -> CliError, exit 2: verified, cli.py:59-62, tests test_score_missing_models_extra_is_plain / test_score_non_midi_score_is_plain.
- (2) whitespace name rejected: verified, config.py:66-67, test_whitespace_name.
- (3) unknown [extras] rejected via KNOWN_EXTRAS: verified, config.py:13 and 107-109, test_unknown_extra.
- (4) per-take failure -> failed.txt, continue, exit 1: verified, cli.py:63-67 and 74-79 (stale failed.txt removed on a clean run).
- (5) pick ranks only labels in the latest results.csv: verified, cli.py:84-90, test_pick_ignores_stale_json.
- (6) numpy-safe JSON: verified, cli.py:70 uses evaluate._np.
- (7) backlog GPL question decided: verified, docs/backlog.md:7-10.

New defects in this diff (all Minor, none blocking):
- cli.py:60: the hint is doubled. audio.py:63's message already ends "(uv sync --extra models)", so the user sees it twice.
- cli.py:59-62: a run-level abort returns before results.csv and failed.txt are rewritten, so `pick` still ranks the previous run. The output is consistent but stale. Accepted under the run-level ruling.
- cli.py:68-70: json.dumps sits outside the per-take try, and `_np` raises TypeError for any numpy type other than integer, floating or ndarray (e.g. np.bool_). Such a value would abort the run with a traceback, where `default=str` did not. None is produced today. Hardening: in `_np`, `if isinstance(o, np.generic): return o.item()`.

Fixes verified: yes
