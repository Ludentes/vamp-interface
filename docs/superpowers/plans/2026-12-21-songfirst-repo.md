# songfirst Repository Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A separate repository, `songfirst`, that lets a maker turn lyrics into a finished song with our score-first
pipeline. It comes with a README and a step-by-step guide.

**Architecture:**
- A uv-managed Python package (`src/songfirst/`) with one `songfirst` CLI driven by a per-song `song.toml`.
- Our two ComfyUI nodes ship alongside the package. Every third-party model and tool is downloaded, never vendored.
- Phase A builds what does not depend on unsettled research: the scaffold, config, LLM client, harness, ranking,
  `doctor` and docs skeleton.
- Phase B ports the composer, renderer and cover once the Russian pitch fix and the guide-voice choice land.
- Phase C is the gate before going public.

**Tech Stack:** Python 3.12, uv, pytest, the GitHub CLI (`gh`), GitHub Actions (CPU), ComfyUI + ACE-Step 1.5,
OpenUtau headless (.NET), sfizz.

**Spec:** `docs/superpowers/specs/2026-12-21-music-repo-design.md` in vamp-interface, including its *Builder check,
settled* section.

**Execution:** after Kirill reviews this plan (his standing preference: he reviews plans before execution). Then
superpowers:subagent-driven-development, a fresh implementer and reviewer per task. The tasks share interfaces
(config, measure, pick), and a shipped mistake becomes public later.

## Global Constraints

- Repository: GitHub, **private** until Phase C passes. Local path `/home/newub/w/songfirst`. Name `songfirst`.
- Licence: Apache-2.0. The vendored `abc_native.py` keeps its YuE Apache-2.0 header verbatim.
- **Use bar: makers may sell their songs.** Every default model, voicebank, sample set and weight must allow
  commercial use of the output. Non-commercial pieces are opt-in extras that `doctor` labels. SongEval
  (CC BY-NC-SA) is off by default.
- LLM: any OpenAI-compatible API, configured by `SONGFIRST_LLM_BASE_URL`, `SONGFIRST_LLM_API_KEY` and
  `SONGFIRST_LLM_MODEL`.
- Languages: English and Russian.
- Platform: Linux with an NVIDIA GPU.
- No audio in git: `*.wav *.flac *.mp3 *.ogg *.m4a *.aac *.opus *.aif *.aiff` are ignored repo-wide.
- No Umka anywhere: not as the example, not mentioned in files, tests, fixtures or commit messages (Kirill).
- No personal names, emails, absolute home paths (`/home/<user>`), listener notes or keys in any file. No real
  person is named in songs or filenames.
- No hard-coded machine paths: every external location comes from `song.toml`, an environment variable or
  `~/.config/songfirst/config.toml`.
- Tests run on CPU, with `uv run pytest`, in the repo's own locked environment (never `--with torch` one-offs).
- Markdown: no numbered section headings.
- Commits: conventional, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Push after each task.

## Review Focus

- **The LLM endpoint returns an error, an empty choice or a non-text body.** `ask` must raise `LLMError` naming the
  stage and the HTTP status, not crash on a `KeyError`. Pinned in Task 3.
- **A `song.toml` with a missing field, an unknown style or language, or a lyrics path that does not exist.** One
  plain sentence naming the field and the fix. Pinned in Task 2.
- **Paths with spaces**, like the offload drive "Seagate Hub", in any configured location. Every subprocess call gets
  argument lists, never shell strings. Pinned in Tasks 2 and 6.
- **An optional scoring model is absent** (SongEval off, no GigaAM for English). The dependent metrics are skipped,
  not failed, and the gate table says "skipped". Pinned in Task 4.
- **ComfyUI is unreachable or lacks our nodes.** `doctor` says which, and how to fix it. Pinned in Task 6.

---

## Phase A: now

### Task 1: Repository scaffold

**Files:**
- Create in `/home/newub/w/songfirst/`: `pyproject.toml`, `LICENSE` (Apache-2.0 text), `.gitignore`, `README.md`,
  `GUIDE.md`, `THIRD_PARTY.md`, `docs/{concepts,styles,troubleshooting,hardware,decisions}.md` (headings and one-line
  intents only), `src/songfirst/__init__.py` (`__version__ = "0.1.0"`), `.github/workflows/tests.yml`,
  `tests/test_package.py`

**Interfaces:**
- Produces: the importable package `songfirst`; `uv run pytest` works; CI runs on push.

- [ ] **Step 1: Write the failing test** `tests/test_package.py::test_version`: `import songfirst; assert songfirst.__version__ == "0.1.0"`.
- [ ] **Step 2: Run it.** `uv run pytest -q`, expected FAIL (no package yet).
- [ ] **Step 3: Create the files.**
  - `pyproject.toml`: src layout, `requires-python = ">=3.12,<3.13"`, a `songfirst = "songfirst.cli:main"` script
    entry, and a pytest dev group.
  - `.gitignore`: the audio list from Global Constraints, plus `.venv/`, `songs/`, `__pycache__/`.
  - CI: `ubuntu-latest`, `astral-sh/setup-uv`, `uv sync`, `uv run pytest -q`.
- [ ] **Step 4: Run it.** `uv run pytest -q`, expected PASS.
- [ ] **Step 5: Create the private GitHub repo and push.** This needs Kirill's go-ahead: it is the first outward
  action. `gh repo create songfirst --private --source . --push`. CI goes green on GitHub.

### Task 2: Song config

**Files:**
- Create: `src/songfirst/config.py`, `tests/test_config.py`, `tests/fixtures/minimal/song.toml` (a two-line neutral lyric written for the test)

**Interfaces:**
- Produces: `load_song(path: Path) -> SongConfig` and `ConfigError(Exception)`.
  - `SongConfig` is a frozen dataclass with these fields:
    - `name: str`
    - `lyrics: Path`, resolved relative to the toml
    - `language: Literal["en", "ru"]`
    - `style: str`, default `"common_practice"`
    - `voice: str | None`
    - `guide_height: Literal["E4", "G4"]`, default `"E4"`
    - `caption: str`, default `"capA_dry"`
    - `seeds: list[int]`, default 1–8
    - `noise_start: int`, default 2
    - `cover_strength: float`, default 1.0
    - `extras: dict[str, bool]`, default `{}`
    - `workdir: Path`, default `<toml dir>/songs/<name>`
  - `KNOWN_STYLES = ("common_practice", "electro_swing")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_loads_minimal`: the minimal fixture parses, with `language == "en"` and `noise_start == 2`.
  - `test_missing_lyrics_names_field`: a missing lyrics file raises `ConfigError` whose message contains `"lyrics"`
    and the path.
  - `test_unknown_style_lists_known`: `style = "polka"` raises `ConfigError` containing `"common_practice"` and
    `"electro_swing"`.
  - `test_bad_language`: `language = "de"` raises `ConfigError` containing `"en"` and `"ru"`.
  - `test_path_with_space`: a lyrics file under a `"Seagate Hub"` temp directory loads, and `lyrics.exists()`.
- [ ] **Step 2: Run them.** `uv run pytest tests/test_config.py -q`, expected FAIL.
- [ ] **Step 3: Implement `load_song`** with `tomllib`, validating field by field, one `ConfigError` per problem.
- [ ] **Step 4: Run them.** Expected PASS.
- [ ] **Step 5: Commit and push.**

### Task 3: LLM client

**Files:**
- Create: `src/songfirst/llm.py`, `tests/test_llm.py`

**Interfaces:**
- Produces: `ask(prompt: str, *, stage: str, log: Path | None = None) -> str` and `LLMError(Exception)`.
  - It reads `SONGFIRST_LLM_BASE_URL`, `SONGFIRST_LLM_API_KEY` and `SONGFIRST_LLM_MODEL`. A missing variable raises
    `LLMError` naming the variable.
  - It POSTs `{base}/chat/completions` with one user message and `temperature` from the optional
    `SONGFIRST_LLM_TEMPERATURE` (default 0.7).
  - It retries HTTP 429 and 5xx three times, waiting 2, 4 and 8 s (the waits are injectable for tests).
  - It appends the prompt and the answer to `log` as JSONL.
  - Standard library only (`urllib.request`).

- [ ] **Step 1: Write the failing tests** against a local `http.server` fake in a thread:
  - `test_returns_content`: a 200 response with `choices[0].message.content == "ok"` returns `"ok"`.
  - `test_retries_then_succeeds`: 429, 429, then 200 returns the answer after 3 calls.
  - `test_gives_up_with_stage`: four 500s raise `LLMError` containing `"harmony"` (the stage) and `"500"`.
  - `test_empty_choices`: a 200 with `{"choices": []}` raises `LLMError` containing `"no answer"`.
  - `test_missing_env`: no `SONGFIRST_LLM_MODEL` raises `LLMError` containing that name.
  - `test_logs_jsonl`: one line per call, with keys `stage`, `prompt` and `answer`.
- [ ] **Step 2: Run them.** Expected FAIL.
- [ ] **Step 3: Implement `ask`.**
- [ ] **Step 4: Run them.** Expected PASS.
- [ ] **Step 5: Commit and push.**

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

### Task 7: Licence audit and docs skeleton

**Files:**
- Modify: `THIRD_PARTY.md`, `README.md`, `docs/concepts.md`, `docs/decisions.md`
- Create: `docs/research/licences/` (saved licence texts and cards; raw copies git-ignored)

**Interfaces:**
- Produces:
  - **`THIRD_PARTY.md`:** a table with one row per component: component, version or commit, source URL, licence,
    commercial use of output (yes / no / unclear), how it is obtained, and whether it is a default.
  - **The components:** ComfyUI, ACE-Step 1.5 turbo, OpenUtau, Awata Weak v3, Oktyabrina, CHiAKi, sfizz, the piano
    SFZ, Pianist Transformer, Whisper, GigaAM, the mel-band roformer separation model, Audiobox Aesthetics, SongEval,
    and the YuE ABC tools.

- [ ] **Step 1: Fetch and save every licence or terms page** with vamp-interface's
  `scripts/research/save_source.py` into `docs/research/licences/`, failed fetches included.
- [ ] **Step 2: Fill the table.** An "unclear" goes to the backlog with the exact question.
- [ ] **Step 3: Write `README.md`.**
  - What it is, and how it works in five steps.
  - Status: "under construction, private".
  - A link to `GUIDE.md`, and an Apache-2.0 note.
- [ ] **Step 4: Write `docs/concepts.md`** (score first, guide, cover controls, noised start, what the gates mean)
  and **`docs/decisions.md`** (curated and self-contained: no links to vamp-interface).
- [ ] **Step 5: Personal-data check.** `grep -rniE "/home/|@gmail|Kirill|umka|умка"` over the repo returns nothing. Commit and
  push.

---

## Phase B: after the Russian pitch fix and the guide-voice choice

These are detailed into tasks when Phase B starts. The open research decides their interfaces. Order:

- **B1, composer port:** `scripts/music_spec` → `songfirst/compose`; `ask_kimi` → `llm.ask`; style-regression
  fixtures from `exp_output/song_spec/staged` and `exp_output/final_v3/staged`, rewritten or regenerated without Umka text (the
  snapshot is re-baselined on the new fixtures, after checking it is identical on the old ones in vamp-interface); `songfirst compose`.
- **B2, render port:** `scripts/music_symbolic` and `ou_headless` → `songfirst/render`, including the pitch model and
  the Russian fix; the `doctor` checks for .NET, OpenUtau, the voicebank, sfizz and the SFZ; `songfirst render`.
- **B3, cover port:** `run_cover.py` → `songfirst/cover` (port and input folder as settings, ComfyUI commit pinned,
  `comfyui/` nodes and the workflow JSON); `songfirst cover`, with `--start-comfy` under a memory cap.
- **B4, re-tune on the chosen default voice:** a GPU spike for guide height, K and cover strength, plus a listening
  round, for EN and RU.
- **B5, `songfirst all` and `export`:** resumable steps (temporary names, renamed when done) and the
  how-it-was-made sheet.
- **B6, example and guide:** compose a new neutral example song (original lyrics, EN and RU) end to end; the full `GUIDE.md` with timings;
  `docs/troubleshooting.md` and `docs/hardware.md`.
- **B7, vamp-interface switch:** `uv pip install -e ../songfirst`, remove `scripts/music_*`, leave pointers.

## Phase C: publication gate

- **C1:** a clean-machine run. A GPU container or fresh Linux user follows `GUIDE.md` word for word and makes the
  example song. Every deviation is fixed in the guide.
- **C2:** `THIRD_PARTY.md` complete, every default allowing commercial use of the output, .
- **C3:** a personal-data scan, CI green, the release with example audio drafted.
- **C4:** flip the repo to public. This needs Kirill's explicit go-ahead.
