---
status: live
topic: music-generation
---

# Electro-swing profile: build progress

Stage 1 of `2026-12-21-electro-swing-profile-design.md`, built on branch `electro-swing-profile` in a separate
worktree. One entry per build step, appended as each step lands.

## Environment

- The project env (`uv run pytest`) does not build here: `dlib` fails to compile. Tests run with
  `uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with mido
  --with librosa --with soundfile --with scipy --with torch python -I -m pytest tests/music_spec tests/music_symbolic
  tests/ace_cover -q`. With librosa in that env, the two librosa adherence tests in `test_scorer.py` pass too.
- Baseline before any change: 337 passed, 1 skipped.

## Step 0: regression baseline

- `scripts/music_spec/style_regression.py` runs every stage validator on the 35 git-tracked staged-artifact sets
  (`exp_output/song_spec/staged/*`, `exp_output/final_v3/staged/*`, including `r1_artifacts.json`), score_spec and
  phrase_check (+ rests inside words) on the 82 git-tracked drafts in `data/song_spec/drafts/**`, and
  `rhythm_feasible` on a grid of 2988 stress patterns × meters × bar counts.
- Snapshots in `tests/music_spec/snapshots/style_regression_{validators,drafts,feasibility}.json`; test
  `tests/music_spec/test_style_regression.py` compares byte for byte.
- `ru_S1_prereview` has no `log.json`; its lyrics are taken as the default for its language.

## Step 1: styles.py

- `Cadence`, `Style`, `COMMON_PRACTICE`, `STYLES`, `style_of` and `METERS` moved to `scripts/music_spec/styles.py`;
  `staged.py` re-imports them (same objects: `tests/music_spec/test_styles.py`). Snapshot identical; 342 passed.

## Step 2: new Style fields

- `meters`, `bpm_range`, `start_on_tonic`, `section_bars_multiple`, `extensions` (by `chord_quality`),
  `role_needs_quality`, `blue_notes`, `min_syllable_s`; `Cadence.last_qualities` (None = any). Defaults reproduce
  common practice; snapshot identical. `Spec.style` (default `"common_practice"`) added so G5 can read the floor.
- `stable_extensions` kept (applies to every quality) because an existing test and probes set it; `extensions`
  adds per-quality tones on top. Plan messages for common practice are byte-identical; other styles get
  " in the <style> style" appended.
- `styles.get_style(name)` raises `unknown style ...; known: ...`. 369 passed.
