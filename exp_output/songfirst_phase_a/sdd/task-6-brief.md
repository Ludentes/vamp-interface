### Task 6: `doctor` and the CLI

**Files:**
- Create: `src/songfirst/doctor.py`, `src/songfirst/cli.py`, `tests/test_doctor.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_song` (Task 2), `evaluate` and `check` (Task 4), `rank` (Task 5).
- Produces:
  - `Check` (a dataclass with `name`, `ok`, `required: bool`, `commercial_ok: bool | None`, `fix: str`);
  - `run_checks(cfg: SongConfig | None) -> list[Check]`;
  - `main(argv: list[str] | None = None) -> int`.
- Subcommands now: `doctor`, `score song.toml`, `pick song.toml`. Later phases add the others.
- What `doctor` checks:
  - `ffmpeg` on PATH;
  - the LLM environment variables;
  - the ComfyUI URL, which answers `/object_info`;
  - our nodes `AceStepCoverControl` and the AAS node present in `/object_info`;
  - the ACE checkpoint file;
  - Whisper;
  - GigaAM, required only when a configured song is Russian;
  - the separation model;
  - SongEval, shown as an opt-in labelled "non-commercial".
- The OpenUtau and sfizz checks arrive in Phase B.

- [ ] **Step 1: Write the failing tests.**
  - `test_comfy_down`: an unreachable URL gives `ok=False`, with `fix` containing `"start ComfyUI"` and the URL.
  - `test_nodes_missing`: a fake `/object_info` without `AceStepCoverControl` gives a `fix` naming the
    `comfyui/ace_cover_control` folder.
  - `test_songeval_marked_noncommercial`: the SongEval check has `required=False` and `commercial_ok=False`.
  - `test_exit_codes`: `main(["doctor"])` returns 1 when a required check fails and 0 when only optional ones fail.
  - `test_paths_with_spaces`: a checkpoint under `"Seagate Hub/"` is found.
- [ ] **Step 2: Run them.** Expected FAIL.
- [ ] **Step 3: Implement.** Subprocess calls take argument lists only. `doctor` prints one line per check: OK,
  MISSING or OPTIONAL, then the fix.
- [ ] **Step 4: Run them.** Expected PASS.
- [ ] **Step 5: Commit and push.**

