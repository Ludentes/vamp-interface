# Task 2 report: song config

Wrote tests/test_config.py (6 tests: the brief's five plus guide_height validation), RED (ModuleNotFoundError songfirst.config), implemented src/songfirst/config.py (load_song, ConfigError, SongConfig, KNOWN_STYLES), GREEN 6 passed, full suite passed.
Fixture: tests/fixtures/minimal/{song.toml,lyrics.txt}.
Notes: first problem raises one ConfigError; lyrics resolved to absolute path; workdir default is unresolved <toml dir>/songs/<name>; explicit workdir is relative to toml. Commit trailer uses Sonnet 5.5 per instruction (constraints file says Opus 5.5). Not pushed.

## Fix report (review hardening)

Changes in src/songfirst/config.py: name rejects "/", "\\", ".", ".."; noise_start 0..7, cover_strength 0.0..1.0, seeds non-empty and unique; missing name/lyrics/language say "<field> is required"; workdir resolved absolute. Tests added in tests/test_config.py (bad name, bounds, edges, missing required, workdir absolute, malformed TOML names path).
Command: `uv run pytest tests/test_config.py -q` -> 22 passed; `uv run pytest -q` -> 23 passed.
