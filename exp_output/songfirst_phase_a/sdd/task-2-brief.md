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

