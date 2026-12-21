# Composer fundamentals on music21 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The composer, validators, scorers and renderer read harmony, meter and rhythm through music21 (behind two modules, `harmony` and `meter`), so blues, jazz_standard and modal soul-jazz are style data on shared tools, and three acceptance songs can be composed on them.

**Architecture:** A thin layer over music21: `scripts/music_spec/harmony.py` (declared keys with modes, chord readings, cadences, melody rules) and `scripts/music_spec/meter.py` (`Metre` weights on our five-level scale, syncopation, the push rule) are the only modules that import music21 besides the existing edge uses. `styles.py` becomes data only. A new pattern engine (`scripts/music_symbolic/patterns.py`, `feel.py`) renders the three new textures; `nocturne` and `electro_swing` render exactly as today. The ABC plus sidecar stays the draft format; whatever the vendored ABC cannot say travels in the sidecar.

**Tech Stack:** Python 3.12, music21 10.5.2 in `.venv-music`, pytest, mido/miditoolkit, the existing ABC/sidecar pipeline, ComfyUI ACE cover drivers (acceptance only).

**Spec:** `docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md` (commit 900e7e39, binding). Also read: builder check `exp_output/composer_fundamentals_design/builder_check.md`, design probes `exp_output/composer_fundamentals_design/probes/` (d1–d4) and `report.md`, audit probes `exp_output/composer_fundamentals/probes/` (p1–p3), frameworks probe `exp_output/music_frameworks/probes/p1_music21_audit_cases.py`.

## Ledger

- Execution method: superpowers:subagent-driven-development, run by Kirill (this plan was written and committed only). Reason: 51 tasks whose interfaces chain across four slices, where a shipped mistake silently changes verdicts on rated drafts, so every task gets a fresh implementer and a fresh reviewer, plus a fresh reviewer per slice gate (spec *Testing*).
- Branch: work in place on `chibi-mesh-deform` (the session's music branch, not `main`); every `git push` in this plan pushes that branch. `### Task N` ids are kept although they are numbered headings: every cross-reference uses them and the plan is executed once (pre-flight ruling F22).
- Slice-start revisions: the controller records `git rev-parse HEAD` here and in `.superpowers/sdd/2026-12-21-composer-fundamentals/progress.md` immediately before Task 3 (harmony), Task 18 (meter), Task 28 (style) and Task 35 (performance); the report tasks 17, 27, 34, 41 diff against them (F23). If one was missed, use the parent of that slice's first task commit. Harmony `____`, meter `____`, style `____`, performance `____`.
- Open question with Kirill: whether our chord-symbol grammar stays. Written per the spec's ruling (it stays and emits spelled music21 chords); the choice is isolated in Task 4 so it can be swapped.
- Pre-flight: `.superpowers/sdd/2026-12-21-composer-fundamentals/preflight.md` (findings F1–F27) and the controller's rulings in that folder's `progress.md` are folded into the task texts below; see *Pre-flight rulings folded* at the end for where each landed. Music21 behaviour the folded rulings rely on was measured in `exp_output/composer_fundamentals_design/preflight_probes/` (q1–q8, each with its `.json`).

## Global Constraints

- Tests only via `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` (targeted subsets during tasks, full suite at each slice gate). In the steps below `$PY` means `/home/newub/w/vamp-interface/.venv-music/bin/python`; a targeted run is `$PY -I -m pytest <test paths> -q`.
- Never `uv run --no-project --with torch`.
- Do not edit vendored `abc_native.py`.
- No audio in git.
- Leave unrelated working-tree changes alone (data/importer, models/flux_sliders, scripts/photo_kiosk, exp_output/spike_no_voice/progress.md, kimi-review stderr, repro-studio tmp dirs).
- Conventional commits with explicit paths (`git add <paths>`, never `-A` or `.`), ending "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; push after each task's commit.
- No numbered markdown section headings.
- No artist name in filenames/captions/tags.
- Songs only about Umka, no other named people.
- When in Rome only under tests/fixtures/.
- GPL projects ideas only (Impro-Visor, MMA, mingus, abjad, pitchtypes, HarmTrace: read, never copy code).
- music21 imported only in harmony and meter modules (the existing edge uses `to_musicxml.py`, `phrase_corpus.py`, `music_eval/evaluate.py` stay, spec *Boundaries*; Task 3 adds a test that enforces this list).
- music21 10.5.2 (pinned in Task 1); music21 objects never parse our chord-symbol strings (Task 4); music21's key finder is never called by `harmony` (spec *Declared key only*).
- Weights stay on our five-level scale: downbeat 1, secondary group start 0.75, beat 0.5, division 0.25, subdivision 0.125.
- Every commit that rewrites `tests/music_spec/snapshots/style_regression_*.json` adds the `--diff` output and one justification line per changed entry to the score-change doc (`$SCORE_CHANGES`, created in Task 1). Snapshot test stays strict.
- Every reviewer brief quotes the review brief from the handbook section *Reference models and review* (Task 2).
- Research docs: frontmatter `status/topic: music-generation`, and update `docs/research/_topics/music-generation.md` in the same commit. Save every fetched page with `scripts/research/save_source.py` (raw + card) at read time.
- Keep scratch, probes and progress for this build under `exp_output/composer_fundamentals_build/` (progress.md appended after each task: date, task, commit, what was written outside commits).

## Review Focus

1. **Off-grid and float positions.** An onset like `0.3333333` (a triplet written as a float) or a 32nd off the twelfth-of-a-quarter grid must get a weight (the grid point within 1e-6, else 0.125), never a KeyError. Pinned in Task 18 (`test_weight_float_and_off_grid`).
2. **Slash chord whose bass is not a chord tone** (`C/D`, `F/G`, pedal bass): `analyse` must still read it (root-position reading, `bass` as written, `inversion = 0`, kind unchanged) instead of raising from music21's inversion. Pinned in Task 7 (`test_slash_chord_non_chord_bass`).
3. **An applied chord at a line end or song end.** Staged lines are analysed one at a time; a `D7` ending line 2 whose target `G` opens line 3 must be confirmed through `next_symbol`, and a `D7` ending the song must give the unconfirmed message, not an IndexError. Pinned in Task 6 (`test_applied_confirmed_across_line_break`, `test_applied_at_song_end`) and Task 13 (validator).
4. **Modal and enharmonic keys through transposition.** `build_song` transposes the key; `F dorian` transposed by +2 must become `G dorian` (not crash on `transpose_key("F dorian")`), and keys like `Cb`, `F#m`, `Gb` must spell and transpose without double sharps in the signature. Pinned in Task 3 (`test_transposed_keys`) and Task 12 (`test_build_song_modal_key`).
5. **Old drafts and artifacts without the new fields.** A draft with no `keys`/`meter_groups`/`timing` in its sidecar, an artifact set with `key: "Cm"` and no `style`, must read exactly as before; the strict snapshot is the net, plus `test_old_sidecar_reads_as_before` (Task 10) and `test_old_artifacts_read_as_before` (Task 13).

## Spec gaps found while planning (and how this plan settles them)

- *Process fix timing*: the spec puts it "in the first commit of the build", the plan's first task is the guard. Settled: Task 2 lands the process-fix text right after the guard, before any theory code (the intent: written before any rule).
- *How a staged plan declares a section key*: the spec covers lead sheet, ABC and sidecar only. Settled (your call): optional `key` on the plan line that starts a section (Task 13).
- *ACE `keyscale` for a modal key*: not stated. Settled (your call): tonic plus `minor` for modes with a minor third (dorian, phrygian, aeolian, locrian, harmonic/melodic minor), `major` otherwise (Task 12).
- *Minor-key collection for G3*: `KeySpec("C","minor").pcs` keeps today's `spec.MINOR` (natural minor plus raised leading tone) so G3 can only rise (Task 3).
- *Where the syncopation fields and `pickups` live before the style slice*: settled as `Style.syncopation` (Task 20) and `Style.form` (Task 23, extended in Task 30).
- *Drum hits with velocities*: `drums.render` accepts `(onset_q, kind)` and `(onset_q, kind, vel)` (Task 39), so the electro path is unchanged.
- *phrase_check calibration*: `phrase_check.degree` must return today's values for major and minor (calibration data is not re-measurable: the 14 MB corpus is not in git). Pinned in Task 11.
- *Meters the snapshot already holds* (found while folding the pre-flight): 19 tracked `data/song_spec/drafts/yue2/*.abc` drafts carry `M:1/4`, `3/8`, `5/8`, `7/8` and `9/8` bars, and the `drafts` snapshot scores them through `Spec.metric_weight` and `Spec.beat_length`. Settled: `Metre` accepts every `n/2`, `n/4`, `n/8` signature; without groups it applies today's `Spec.metric_weight`/`beat_length` rule exactly (the *legacy rule*), so those drafts score byte-identically; the group rule applies only when groups are given (Task 18).
- *Rank equivalence with music21* (measured in pre-flight probes q3/q4): strict rank equivalence on the sixteenth grid holds for the five old meters and for `3+2/4`, `2+3/4`; it cannot hold for `2+2+3/8`, `3+2+2/8`, `2+2+2+3/8` (the spec's own group rule gives the first group start after the downbeat 0.75 where music21 ties all group starts at 0.5), nor for `4+3/4` (music21 splits the four-group as 2+2 and ranks its eighths below the three-group's), nor on the 1/12 grid for 2/4, 3/4, 6/8 (music21 has a level below our 0.125 floor at triplet positions). No meter has an inversion (ours a<b where music21 says a>b) on either grid. Settled for the property test: strict equivalence where it holds, *no inversion* everywhere (Task 18), and the deviation recorded as a spec amendment in `$SCORE_CHANGES` (Task 1). Kirill may overrule (then the group rule changes, a spec edit).

---

# Harmony slice

### Task 1: Guard first: electro-swing sets in the snapshot, `--diff`, music21 pinned

**Files:**
- Modify: `scripts/music_spec/style_regression.py` (`ARTIFACT_ROOTS`, new `DRAFT_ROOTS`, `diff`, `--diff`, `--against`)
- Modify: `tests/music_spec/test_style_regression.py`
- Rewrite: `tests/music_spec/snapshots/style_regression_{validators,drafts,feasibility}.json` (additions only)
- Create: `tests/music_spec/test_theory_env.py`
- Modify: `docs/archive-locations.md` (the `.venv-music` paragraph)
- Create: `docs/research/<execution date>-composer-fundamentals-score-changes.md` (= `$SCORE_CHANGES`; frontmatter `status: live`, `topic: music-generation`)
- Modify: `docs/research/_topics/music-generation.md` (it exists: append one pointer line, never rewrite)
- Create: `exp_output/composer_fundamentals_build/progress.md`

**Interfaces:**
- Produces: `style_regression.ARTIFACT_ROOTS = ("exp_output/song_spec/staged", "exp_output/final_v3/staged", "exp_output/electro_swing/acceptance/staged")`; `style_regression.DRAFT_ROOTS = ("data/song_spec/drafts", "exp_output/electro_swing/acceptance/drafts")`; `style_regression.diff(old: dict[str, dict], new: dict[str, dict]) -> list[str]` (one line per changed leaf: `"{part} {key} {path}: {old!r} -> {new!r}"`, plus `"{part} {key}: added"` / `"removed"`); CLI `--diff` (prints `diff(snapshot files, current)`, exit 1 if non-empty) and `--against REV` (reads the snapshot files from `git show REV:<path>` instead of the working tree). Later report tasks use `--diff --against <slice-start rev>`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/music_spec/test_theory_env.py
def test_music21_version_pinned():
    import music21
    assert music21.VERSION_STR == "10.5.2", (
        "design probes were measured on music21 10.5.2; run: uv pip install --python "
        "/home/newub/w/vamp-interface/.venv-music/bin/python music21==10.5.2")

# tests/music_spec/test_style_regression.py (add)
def test_snapshot_covers_electro_swing(snap):
    assert any(k.startswith("exp_output/electro_swing/acceptance/staged/") for k in snap["validators"])
    assert sum(k.startswith("exp_output/electro_swing/acceptance/drafts/") for k in snap["drafts"]) == 3
    assert sum("drafts/umka_v3/" in k for k in snap["drafts"]) == 10

def test_diff_lists_changed_added_removed():
    old = {"drafts": {"a": {"x": 1, "y": [1]}, "gone": {}}}
    new = {"drafts": {"a": {"x": 2, "y": [1]}, "new": {}}}
    out = R.diff(old, new)
    assert "drafts a x: 1 -> 2" in out and "drafts gone: removed" in out and "drafts new: added" in out
    assert len(out) == 3
```

- [ ] **Step 2: Run to verify the new ones fail**

Run: `$PY -I -m pytest tests/music_spec/test_theory_env.py tests/music_spec/test_style_regression.py -q`
Expected: `test_theory_env` passes already (10.5.2 is installed); `test_snapshot_covers_electro_swing` and `test_diff_*` FAIL.

- [ ] **Step 3: Pin music21 in the venv and record it**

Run: `uv pip install --python /home/newub/w/vamp-interface/.venv-music/bin/python music21==10.5.2` (expected: already satisfied). Add one sentence after the `.venv-music` paragraph of `docs/archive-locations.md`: music21 is pinned at 10.5.2 (the composer-fundamentals probes' version), with that command, and `tests/music_spec/test_theory_env.py` fails when it differs.

- [ ] **Step 4: Implement the roots, `diff`, `--diff`, `--against`**

`snapshot()` reads drafts from `tracked(DRAFT_ROOTS, (".abc",))`. `lyrics_for` already reads each electro set's `log.json`. `diff` walks nested dicts and lists by key/index (path joined with spaces); no theory code changes.

- [ ] **Step 5: Check the rewrite only adds entries, then rewrite once**

Run: `$PY -m scripts.music_spec.style_regression --diff`
Expected: only `added` lines, all under `exp_output/electro_swing/acceptance/`; zero `->` lines. If any `->` line appears, stop and report (today's verdicts moved without a code change). Save the output to `exp_output/composer_fundamentals_build/task01_diff.txt`. Then run `$PY -m scripts.music_spec.style_regression --write`.

- [ ] **Step 6: Run tests and the guard**

Run: `$PY -I -m pytest tests/music_spec/test_theory_env.py tests/music_spec/test_style_regression.py -q`
Expected: PASS. Confirm d3's baseline: every electro draft has `"pass": true` and every electro staged stage has `[]` in the new snapshot.

- [ ] **Step 7: Start the score-change doc and progress file**

`$SCORE_CHANGES` gets an intro (what it records, the expected-changes list from spec *Testing*, and a short *Spec amendments* list: `meter.felt` keeps `weight_at -> float` instead of the spec's `metre_at -> Fraction`, compatible with `Spec.felt_onsets` and `align`; `Chord.triad` stays computed from intervals, since a reading needs a key; `Metre` keeps the legacy rule for ungrouped meters the yue2 drafts use; the music21 rank check is strict only where the group rule allows it, *no inversion* elsewhere (see *Spec gaps found while planning*); the rhythm score keeps today's syncopation count (Task 20)), and a section *Guard additions* with the Step 5 output summarised (N entries added, none changed). Append its pointer line to the existing `_topics/music-generation.md`. Start `exp_output/composer_fundamentals_build/progress.md`.

- [ ] **Step 8: Commit**

```bash
git add scripts/music_spec/style_regression.py tests/music_spec/test_style_regression.py tests/music_spec/test_theory_env.py tests/music_spec/snapshots/ docs/archive-locations.md docs/research/*-composer-fundamentals-score-changes.md docs/research/_topics/music-generation.md exp_output/composer_fundamentals_build/
git commit -m "test(music): guard electro-swing drafts and staged sets in style_regression; pin music21 10.5.2" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 2: Process fix in the handbook

**Files:**
- Modify: `docs/research/2026-12-20-composing-process-handbook.md` (new section *Reference models and review* after *Stage 6: check the whole and listen*; one checklist line in *Stage 6*)
- Modify: `docs/CHANGELOG.md`

**Interfaces:**
- Produces: the review brief text every later reviewer brief quotes.

- [ ] **Step 1: Write the section**

Content from spec *Process fix*: before writing a theory rule, name the library that models the concept (music21 for harmony and meter), test the rule against it and, for harmony, against the annotated corpus; never hand-roll what the design's "use X" line names. Then the review brief, verbatim: "List every 'use X' line in the design. For each, find the code that implements that concept and say whether it calls X. A hand-rolled table, parser or weight function for a concept the design assigns to a library is a High finding." *Stage 6* gains: "- [ ] Theory code: run the review brief in *Reference models and review*." No numbered headings.

- [ ] **Step 2: Check the brief text is exact**

Run: `grep -c "is a High finding" docs/research/2026-12-20-composing-process-handbook.md` → `1`.

- [ ] **Step 3: Commit**

```bash
git add docs/research/2026-12-20-composing-process-handbook.md docs/CHANGELOG.md
git commit -m "docs(music): handbook process fix — reference models and the theory review brief" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 3: `harmony.KeySpec` and `parse_key`; the music21 import boundary

**Files:**
- Create: `scripts/music_spec/harmony.py`
- Create: `tests/music_spec/test_harmony.py`
- Create: `tests/music_spec/test_theory_boundary.py`

**Interfaces:**
- Produces (spec *Interface of `harmony`*):
  - `@dataclass(frozen=True) class KeySpec: tonic: str; mode: str` with `pcs -> frozenset[int]`, `degree(pitch: int | str) -> tuple[int, int]`, `spell(midi: int) -> str`, `abc_key() -> str`, `transposed(semitones: int) -> KeySpec`, `is_minor_third -> bool` (property), `name -> str` (property: `"Eb"` for major, `"Cm"` for minor, `"F dorian"`, `"A harmonic_minor"` for the others; the form `parse_key` reads back) and `__str__` returning `name` (F5: `form["key"]` strings and the sidecar `keys` are written with it).
  - `MODES = ("major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "aeolian", "locrian", "harmonic_minor", "melodic_minor")`.
  - `parse_key(text: str) -> KeySpec`: accepts `Eb`, `F#`, `Cm`, `Bbm`, `F dorian`, `D Mixolydian`, `A harmonic_minor`; `ValueError` naming the accepted forms otherwise.
  - `_m21()` lazy import helper; every music21 exception inside `harmony` re-raised as `ValueError` naming our input.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_key_forms():
    assert parse_key("Eb") == KeySpec("Eb", "major") and parse_key("Cm") == KeySpec("C", "minor")
    assert parse_key("F dorian") == KeySpec("F", "dorian") and parse_key("D Mixolydian").mode == "mixolydian"
    with pytest.raises(ValueError, match="F dorian"):   # the message lists the forms
        parse_key("H blues")

def test_name_roundtrips():
    assert [str(parse_key(k)) for k in ("Eb", "Cm", "Bbm", "F dorian", "D Mixolydian", "A harmonic_minor")] \
        == ["Eb", "Cm", "Bbm", "F dorian", "D mixolydian", "A harmonic_minor"]
    assert all(parse_key(parse_key(k).name) == parse_key(k) for k in ALL_30_KEYS)

def test_pcs():
    assert parse_key("F dorian").pcs == {5, 7, 8, 10, 0, 2, 3}
    assert parse_key("Cm").pcs == {0, 2, 3, 5, 7, 8, 10, 11}      # = old spec.MINOR: raised leading tone kept
    assert parse_key("C").pcs == {0, 2, 4, 5, 7, 9, 11}

def test_degree_and_spell():
    assert parse_key("Cm").degree(63) == (3, 0) and parse_key("C").degree(63) == (3, -1)
    assert parse_key("Cm").spell(63) == "Eb4" and parse_key("E").spell(63) == "D#4"
    assert parse_key("F dorian").degree("Ab4") == (3, 0)

@pytest.mark.parametrize("key", ALL_30_KEYS)   # the 15 spelled major keys and their 15 relative minors
def test_spell_roundtrips_through_staged_midi(key):
    k = parse_key(key)
    assert all(staged.midi(k.spell(m)) == m for m in range(48, 85))

def test_abc_key_keeps_the_signature():
    assert [parse_key(k).abc_key() for k in ("F dorian", "D mixolydian", "Eb", "Ebm", "E phrygian", "A harmonic_minor")] \
        == ["Cm", "G", "Eb", "Ebm", "Am", "Am"]

def test_transposed_keys():
    assert parse_key("F dorian").transposed(2) == KeySpec("G", "dorian")
    assert parse_key("B").transposed(1).tonic == "C" and parse_key("Eb").transposed(-1).tonic == "D"
    assert "##" not in parse_key("F#m").transposed(1).spell(66)
    assert parse_key("Cb").spell(59) == "Cb4" and parse_key("Gb").transposed(0) == KeySpec("Gb", "major")

# tests/music_spec/test_theory_boundary.py
ALLOWED = {"scripts/music_spec/harmony.py", "scripts/music_spec/meter.py", "scripts/music_spec/to_musicxml.py",
           "scripts/music_spec/phrase_corpus.py", "scripts/music_eval/evaluate.py"}
def test_music21_imported_only_at_the_seams():
    hits = {p for p in git_ls_files("scripts") if p.endswith(".py") and re.search(r"^\s*(from|import) music21", read(p), re.M)}
    assert hits <= ALLOWED
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -I -m pytest tests/music_spec/test_harmony.py tests/music_spec/test_theory_boundary.py -q`
Expected: FAIL with `ModuleNotFoundError: scripts.music_spec.harmony` (boundary test passes).

- [ ] **Step 3: Implement `KeySpec` and `parse_key` in `scripts/music_spec/harmony.py`**

music21 `key.Key(tonic, mode)` for the seven modes; `scale.HarmonicMinorScale` / `MelodicMinorScale` for the two minors; flats translated to music21's `-` at this one place. `degree` via `getScaleDegreeAndAccidentalFromPitch`; `spell` via the key's pitch spelling (`Pitch(midi)` respelled to the key's accidental), returned in our `Eb4` form (octave follows the letter, as `staged.midi`). `abc_key`: minor-third modes → the minor key with the same signature, others → the major key with the same signature, harmonic/melodic minor → `<tonic>m`. `transposed` picks, of the enharmonic tonics, the one whose signature has at most 7 accidentals and fewer of them (tie: keep the letter music21's `transpose` gives).

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -I -m pytest tests/music_spec/test_harmony.py tests/music_spec/test_theory_boundary.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/harmony.py tests/music_spec/test_harmony.py tests/music_spec/test_theory_boundary.py
git commit -m "feat(music): harmony.KeySpec — declared keys with modes on music21" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 4: Chord grammar emits spelled music21 chords (the swappable ruling)

This task alone carries the ruling "our lead-sheet grammar stays, music21 never parses a symbol string". If Kirill rules otherwise, replace this task's two units (`spec.quality_spelling` and `harmony.m21_chord`) and nothing downstream changes: every later task reaches music21 chords only through `harmony.m21_chord(chord)`.

**Files:**
- Modify: `scripts/music_spec/spec.py` (`SPELLINGS`, `ALTERATION_NAMES`, `quality_spelling`, `Chord` fields, `parse_chord`)
- Modify: `scripts/music_spec/harmony.py` (`m21_chord`)
- Create: `tests/music_spec/test_chord_spelling.py`

**Interfaces:**
- Consumes: `harmony` lazy music21 import (Task 3).
- Produces:
  - `spec.SPELLINGS: dict[str, tuple[str, ...]]`: canonical quality → music21 interval names from the root, one per entry of `QUALITY_INTERVALS` (`"7": ("P1", "M3", "P5", "m7")`, `"13": ("P1", "M3", "P5", "m7", "M9", "M13")`, `"69": ("P1", "M3", "P5", "M6", "M9")`, `"7alt": ("P1", "M3", "m7", "m9", "A9", "A11", "m13")`, `"dim7": ("P1", "m3", "d5", "d7")` …).
  - `spec.ALTERATION_NAMES = {"b9": "m9", "9": "M9", "#9": "A9", "11": "P11", "#11": "A11", "b13": "m13", "13": "M13", "b5": "d5", "#5": "A5"}`.
  - `spec.quality_spelling(quality: str) -> tuple[str, ...]`: same parse path and errors as `quality_intervals`.
  - `Chord` gains `root_name: str = ""`, `bass_name: str = ""`, `spelling: tuple = ()` (defaults keep other constructors working); `parse_chord` fills them as written (`Bb`, `F#`, `Ebb`).
  - `harmony.m21_chord(c: Chord) -> music21.chord.Chord`: root spelled as written, intervals from `c.spelling`, bass from `c.bass_name`; never `harmony.ChordSymbol`.

- [ ] **Step 1: Write the failing tests**

```python
D1_SYMBOLS = (...)   # literal tuple, copied (not loaded) from exp_output/composer_fundamentals_design/probes/
                     # d1_chordsymbol_coverage.json: the "sym" of every entry in its same (60), differ (12) and error (38) lists = 110
def interval_semitones(name: str) -> int:   # test helper; tests may import music21 (the boundary covers scripts/ only)
    from music21 import interval
    return interval.Interval(name).semitones

@pytest.mark.parametrize("sym", D1_SYMBOLS)
def test_spelled_chord_has_our_pitch_classes(sym):
    c = parse_chord(0.0, sym)
    assert {p.pitchClass for p in harmony.m21_chord(c).pitches} == set(c.pcs)

@pytest.mark.parametrize("q", sorted(QUALITY_INTERVALS))
def test_spelling_agrees_with_semitones(q):
    assert sorted(interval_semitones(n) % 12 for n in SPELLINGS[q]) == sorted(i % 12 for i in QUALITY_INTERVALS[q])

def test_d1_traps():
    assert harmony.m21_chord(parse_chord(0, "Bb7")).root().name == "B-"
    assert harmony.m21_chord(parse_chord(0, "Ebm7")).root().name == "E-"
    assert set(parse_chord(0, "C-").pcs) == {0, 3, 7}                       # our alias: minor, not C-flat
    assert 5 not in parse_chord(0, "G13").intervals                         # no added 11th
    assert {4, 7} <= parse_chord(0, "C69").intervals
    assert harmony.m21_chord(parse_chord(0, "C/E")).bass().name == "E"
    assert parse_chord(0, "G7(b9,#11)").spelling == ("P1", "M3", "P5", "m7", "m9", "A11")

def test_music21_never_parses_symbols():   # a tripwire, not a proof (an aliased import evades it); reviewers check too
    assert "ChordSymbol(" not in Path("scripts/music_spec/harmony.py").read_text()
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -I -m pytest tests/music_spec/test_chord_spelling.py -q`
Expected: FAIL (`SPELLINGS` / `m21_chord` not defined).

- [ ] **Step 3: Implement** the table, `quality_spelling` (alterations replace their natural form by name, as `quality_intervals` does by semitone), the `Chord` fields and `m21_chord` (`interval.Interval(name).transposePitch(root)` per name).

- [ ] **Step 4: Run tests to verify they pass, and the existing chord tests**

Run: `$PY -I -m pytest tests/music_spec/test_chord_spelling.py tests/music_spec/test_scorer.py -q`
Expected: PASS (no existing assertion changes).

- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/spec.py scripts/music_spec/harmony.py tests/music_spec/test_chord_spelling.py
git commit -m "feat(music): chord grammar emits spelled music21 chords (ruling: music21 never parses symbols)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 5: `harmony.analyse` core: readings, figures, functions, modal kinds, menu first

**Files:**
- Modify: `scripts/music_spec/harmony.py`
- Modify: `scripts/music_spec/styles.py` (add `MenuEntry`, `Style.chord_menu: tuple = ()`; no other change)
- Modify: `tests/music_spec/test_harmony.py`

**Interfaces:**
- Consumes: `KeySpec`, `m21_chord`, `styles.chord_quality`.
- Produces:
  - `ChordReading` exactly as the spec's interface (fields `symbol, root, bass, pcs, quality, degree, alteration, inversion, seventh, kind, function, target, confirmed, figure`).
  - `class Progression: readings: list[ChordReading]` (methods added in Tasks 7–9).
  - `analyse(symbols: list[str], key: KeySpec, style, next_symbol: str | None = None) -> Progression`.
  - `styles.MenuEntry(figure: str, kind: str, function: str, explain: str, handbook: str)` (frozen).
  - `KINDS`, `FUNCTIONS` constants (the spec's lists).
- `Style.chord_menu` is an **override table only** (an entry decides the reading of a chord whose figure matches); it is never an allow-list. Which kinds a style allows is a separate field, `Style.allowed_kinds` (Task 28, F7).
- Function of a diatonic chord (F1): **music21 first.** `analysis.harmonicFunction.romanToFunction(RomanNumeral(figure, key))`, mapped by the upper case of its first letter (`T`/`Tp`/`tP`→T, `S`/`Sp`/`s`/`sG`→S, `D`/`d`→D). Measured on 10.5.2 (pre-flight probe q1): C major I=T, ii=Sp, iii=Dp, IV=S, V/V7=D, vi=Tp, vii°/vii°7/viiø7=None; C minor i=t, ii°=Sp, III=tP, iv=s, v=d, V/V7=D, VI=sP, VII=dP, vii°/vii°7=None. Exactly three named exceptions, each a commented `if` in `harmony._function` (not a table), because music21 does not decide them or decides them against today's verdicts:
  1. vii°, vii°7, viiø7 → `D`. music21 returns `None` (no function); every theory text and the plan's tests treat the leading-tone chord as dominant.
  2. VI in a minor key → `T`. music21 says `sP` (subdominant parallel); today's `Style.roles` reads it `TS` (tonic substitute), and the DC and Picardy/PAC patterns (Task 8) rely on that, so keeping T keeps those verdicts.
  3. iii in major, III and VII in minor → `colour`. music21 says `Dp`, `tP`, `dP`; today's roles give them no function ("other"), and reading iii as D would turn `Em → C` into a PAC and move verdicts.
  Everything else (including ii=S, vi=T, minor v=D) comes from music21. The guard (`--diff`) is the check that the exceptions keep today's verdicts; any verdict change from a function reading is a stop.
- Rules in this task: menu first (spec *Order of reading*), diatonic (function as above), modal (every chord on the mode's collection: `kind = modal`, function colour except the tonic T), display figure from structured fields (degree, front alteration, quality, inversion, seventh; never `figure` strings). Chromatic chords not yet classified get `kind = chromatic`, `function = colour`. Cache `functools.lru_cache` keyed on `(symbols tuple, key, next_symbol, style.name)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("sym,fig,fn", [("C", "I", "T"), ("Dm", "ii", "S"), ("F", "IV", "S"), ("G7", "V7", "D"),
                                        ("Am", "vi", "T"), ("Bdim", "vii°", "D")])
def test_diatonic_major(sym, fig, fn):
    r = analyse([sym], parse_key("C"), CP).readings[0]
    assert (r.figure, r.function, r.kind) == (fig, fn, "diatonic")

def test_diatonic_minor():
    rs = analyse(["Cm", "Fm", "G7", "Ab"], parse_key("Cm"), CP).readings
    assert [r.figure for r in rs] == ["i", "iv", "V7", "VI"] and [r.function for r in rs] == ["T", "S", "D", "T"]

def test_function_exceptions_are_the_three_named():   # F1: music21 first; these three are the only overrides
    assert analyse(["Em"], parse_key("C"), CP).readings[0].function == "colour"                  # iii (music21: Dp)
    assert [r.function for r in analyse(["Eb", "Bb"], parse_key("Cm"), CP).readings] == ["colour", "colour"]  # III, VII
    assert analyse(["Bdim7", "Cm"], parse_key("Cm"), CP).readings[0].function == "D"              # vii°7 (music21: None)
    assert analyse(["Ddim"], parse_key("Cm"), CP).readings[0].function == "S"                     # ii° from music21 (Sp)

def test_dorian_modal_readings():
    rs = analyse(["Fm7", "Bb7", "Dm7"], parse_key("F dorian"), CP).readings
    assert [(r.figure, r.kind) for r in rs] == [("i7", "modal"), ("IV7", "modal"), ("vi7", "modal")]
    assert [r.function for r in rs] == ["T", "colour", "colour"]

def test_figure_has_no_figured_bass_noise():
    assert analyse(["Ab7"], parse_key("C"), CP).readings[0].figure == "bVI7"   # music21 says bVI7#5#3 (d4)

def test_menu_entry_decides_reading():
    st = dataclasses.replace(CP, name="t_menu", chord_menu=(MenuEntry("I7", "diatonic", "T", "blues tonic", "Blues"),))
    r = analyse(["C7", "F7"], parse_key("C"), st).readings[0]
    assert (r.function, r.kind, r.target) == ("T", "diatonic", None)

def test_unreadable_symbol_names_it():
    with pytest.raises(ValueError, match="Cxyz"):
        analyse(["C", "Cxyz"], parse_key("C"), CP)

def test_cache_key_includes_style():
    st = dataclasses.replace(CP, name="t_menu2", chord_menu=(MenuEntry("I7", "diatonic", "T", "", ""),))
    assert analyse(["C7", "F"], parse_key("C"), st).readings[0].function != \
        analyse(["C7", "F"], parse_key("C"), CP).readings[0].function
```

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_harmony.py -q` → FAIL (`analyse` not defined).

- [ ] **Step 3: Implement** `ChordReading`, `Progression`, `analyse` and `MenuEntry` per the interface. Menu matching compares the reading's figure built by the general path (applied figures excluded: they stay permission only, Task 6).

- [ ] **Step 4: Run** — same command → PASS; also `$PY -I -m pytest tests/music_spec/test_styles.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/harmony.py scripts/music_spec/styles.py tests/music_spec/test_harmony.py
git commit -m "feat(music): harmony.analyse — chord readings in the declared key, style menu first" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 6: Applied chords confirmed by the next chord; tritone substitutes and backdoor

**Files:**
- Modify: `scripts/music_spec/harmony.py`
- Modify: `tests/music_spec/test_harmony.py`

**Interfaces:**
- Produces: readings of kind `applied` (`target` = the target's figure in the local key, `confirmed`), `tritone_sub` (`figure` `subV7/x`), `backdoor` (`bVII7`), all function `D`; `harmony.unconfirmed_message(r: ChordReading, key: KeySpec) -> str` → `"D7 is V7/V: it should go to G (or to another applied chord)"`. An unconfirmed reading has `target = None`, so the function recomputes the would-be target from `r.root` and the key (F9): for a dominant-quality chord the target root is a perfect fifth below `r.root`, for a dim7/ø7 a semitone above; the figure is the V7/x (vii°7/x) that target would give, the name is `key.spell` of the target root. No new `ChordReading` field.
- Rule: spec *Applied target confirmed by the next chord* (candidate = dominant quality, dim7/ø7, or major triad not diatonic; read in the next chord's key, tonic = next root, mode from its third; V/V7/vii°/vii°7/viiø7 and the next chord not the local tonic → applied, confirmed; chains confirm too; otherwise music21's plain reading: `diatonic` when the chord lies on the key's collection (`G7 C` in C stays a diatonic V7), else `kind = chromatic`). `preferSecondaryDominants` is never used. An applied menu entry is permission only.
- Deceptive resolution (F8): a candidate whose next chord is **not** its target is still `confirmed = True` when the next chord's root lies a semitone or a whole tone **above the applied chord's own root** (V7/x → the chord that VI or bVI would be in x's key: `E7 → F` in C, `E7 → F#m`) and the style permits deceptive moves, and the would-be target (a fifth below the root) is not the local tonic (`G7 Am` / `G7 Ab` in C stay a diatonic V7 read by Task 8's DC pattern, not "V7/I"). The permission is `Style.deceptive: bool = True` (added to the schema in Task 28, `False` for blues in Task 31); until Task 28 read it with `getattr(style, "deceptive", True)`. The reading keeps `figure = V7/x` with `target` = x's figure (the expected target, not the chord that followed).
- Tritone substitute vs augmented sixth (F3): with **no previous chord**, or a previous chord whose function is not T or S, a dominant chord a semitone above the next chord's root reads `tritone_sub` (`Ab7 G` in C → `subV7/V`). The same symbols with a T or S chord before them and V or a cadential I6/4 after read `aug6` (Task 7), so Task 6 only claims the no-previous-chord form.

- [ ] **Step 1: Write the failing tests**

```python
def test_secondary_dominant_confirmed():
    r = analyse(["D7", "G"], parse_key("C"), CP).readings[0]
    assert (r.kind, r.figure, r.target, r.confirmed, r.function) == ("applied", "V7/V", "V", True, "D")
    assert analyse(["F#dim7", "G"], parse_key("C"), CP).readings[0].figure == "vii°7/V"

def test_secondary_dominant_unconfirmed():
    r = analyse(["D7", "C"], parse_key("C"), CP).readings[0]
    assert r.kind == "chromatic" and r.figure == "II7" and r.confirmed is None
    assert unconfirmed_message(analyse(["D7"], parse_key("C"), CP, next_symbol="C").readings[0], parse_key("C")) \
        == "D7 is V7/V: it should go to G (or to another applied chord)"

def test_d4_traps():
    assert analyse(["Eb", "Cm"], parse_key("Cm"), CP).readings[0].kind != "applied"
    assert analyse(["Bb", "Eb"], parse_key("Bb"), CP).readings[0].kind == "diatonic"   # diatonic triad, not V/IV

def test_chain_and_deceptive():
    rs = analyse(["E7", "A7", "D7", "G7", "C"], parse_key("C"), CP).readings
    assert all(r.confirmed for r in rs[:3]) and [r.figure for r in rs[:3]] == ["V7/vi", "V7/ii", "V7/V"]
    r = analyse(["E7", "F"], parse_key("C"), CP).readings[0]                         # deceptive: F a semitone above E
    assert (r.kind, r.figure, r.confirmed) == ("applied", "V7/vi", True)
    no_dc = dataclasses.replace(CP, name="t_no_deceptive", deceptive=False) if hasattr(CP, "deceptive") else None
    if no_dc:                                                                       # runs once Task 28 adds the field
        assert analyse(["E7", "F"], parse_key("C"), no_dc).readings[0].confirmed is None
    assert analyse(["E7", "C"], parse_key("C"), CP).readings[0].confirmed is None   # C is a third below: not deceptive

def test_tritone_sub_and_backdoor():
    assert analyse(["Db7", "C"], parse_key("C"), CP).readings[0].figure == "subV7"
    assert analyse(["Ab7", "G"], parse_key("C"), CP).readings[0].figure == "subV7/V"   # no previous chord: not aug6 (F3)
    r = analyse(["Bb7", "C"], parse_key("C"), CP).readings[0]
    assert (r.kind, r.function) == ("backdoor", "D")

def test_applied_confirmed_across_line_break():
    assert analyse(["C", "D7"], parse_key("C"), CP, next_symbol="G").readings[-1].confirmed is True

def test_applied_at_song_end():
    r = analyse(["C", "D7"], parse_key("C"), CP, next_symbol=None).readings[-1]
    assert r.kind == "chromatic" and "should go to G" in unconfirmed_message(r, parse_key("C"))
```

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_harmony.py -q` → FAIL.
- [ ] **Step 3: Implement** the rule above; the message names the target spelled in the local key (`KeySpec.spell` of the expected root).
- [ ] **Step 4: Run** — same command → PASS.
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/harmony.py tests/music_spec/test_harmony.py
git commit -m "feat(music): applied chords confirmed by the next chord; tritone subs and backdoor" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 7: Mixture, Neapolitan, augmented sixths, mediants, diminished embellishments, Picardy, inversions

**Files:**
- Modify: `scripts/music_spec/harmony.py`
- Modify: `tests/music_spec/test_harmony.py`

**Interfaces:**
- Produces: kinds `mixture` (function of the chord it replaces), `neapolitan` (S, figure `bII6`), `aug6` (S, figures `It6`/`Fr6`/`Ger6`, from music21's `isItalianAugmentedSixth` family), `mediant` (colour; root a third from the **previous chord's root**, either direction, and a quality change: its quality differs from the diatonic chord on that root, or its root is off the key's collection; or a style menu figure), `common_tone` (embellishing; dim7 sharing the next chord's root), `passing_dim` (passing; dim7 between chords a step apart), `picardy` (T; final tonic with a major third in a minor key); `inversion` from the slash bass; `Progression.six_four_violations() -> list[int]` (indices of second-inversion chords that are not cadential (I6/4 before V), passing or pedal).
- Augmented sixth context (F3): `aug6` needs a previous chord of function T or S **and** a next chord that is V (any dominant quality on degree 5) or a cadential I6/4. music21 does not call our spelling of `Ab7` (Ab C Eb **Gb**) an augmented sixth: `isGermanAugmentedSixth()` is False and `romanNumeralFromChord` gives `bVI75#3` (pre-flight probe q2); with F# it says `Ger65`. So in that context `harmony` respells the chord's minor seventh as an augmented sixth (Gb → F#, one interval: `m7` → `A6` from the root) and then asks music21's `isItalianAugmentedSixth`/`isFrenchAugmentedSixth`/`isGermanAugmentedSixth` for the figure. Without that context the chord stays Task 6's `tritone_sub` (`Ab7 G` → `subV7/V`).
- Order (F2): **passing_dim → applied (Task 6) → aug6 → tritone_sub/backdoor (Task 6) → neapolitan → common_tone → mixture → mediant → picardy → chromatic.** `passing_dim` runs first only when the dim7 has both a previous and a next chord, its root lies a semitone above the previous chord's root and a semitone below the next chord's root (`C C#dim7 Dm`); otherwise the applied rule reads a dim7 first, so a confirmed vii°7/x stays applied (`F#dim7 G`). Every textbook passing dim7 is also a leading-tone chord of its goal, so applied-first would make `passing_dim` unreachable (spec *Rules* names both kinds and no order). Mixture runs before mediant, so a chord on the parallel minor's collection (`C Ab ...`) is mixture whatever follows; a mediant is a chord a third away that is neither applied nor borrowed (`C E C`).

- [ ] **Step 1: Write the failing tests** (cases copied as literals from audit p1 `vocabulary` and frameworks p1 `cases`)

```python
@pytest.mark.parametrize("syms,key,i,kind,fig,fn", [
    (["C", "Fm", "C"], "C", 1, "mixture", "iv", "S"),
    (["C", "Ab", "G7"], "C", 1, "mixture", "bVI", "T"),       # replaces vi
    (["Cm", "Db/F", "G7"], "Cm", 1, "neapolitan", "bII6", "S"),
    (["C", "Ab7", "G"], "C", 1, "aug6", "Ger6", "S"),          # T before, V after: respelled Gb -> F#, then music21 says German
    (["C", "E", "C"], "C", 1, "mediant", "III", "colour"),     # a third from the previous root, major where iii is minor;
                                                               # not borrowed (C minor has Eb), not applied (III of C, not V of C)
    (["C", "C#dim7", "Dm"], "C", 1, "passing_dim", "#i°7", "passing"),
    (["C", "Cdim7", "C"], "C", 1, "common_tone", "ct°7", "embellishing"),
    (["Cm", "G7", "C"], "Cm", 2, "picardy", "I", "T"),
])
def test_chromatic_kinds(syms, key, i, kind, fig, fn):
    r = analyse(syms, parse_key(key), CP).readings[i]
    assert (r.kind, r.figure, r.function) == (kind, fig, fn)

def test_order_passing_dim_vs_applied_and_mixture_vs_mediant():   # F2
    assert analyse(["F#dim7", "G"], parse_key("C"), CP).readings[0].kind == "applied"          # no previous chord
    assert analyse(["C", "F#dim7", "G"], parse_key("C"), CP).readings[1].kind == "applied"     # C -> F# is not a semitone
    assert analyse(["C", "Ab", "C"], parse_key("C"), CP).readings[1].kind == "mixture"         # borrowed beats mediant
    assert analyse(["Ab7"], parse_key("C"), CP).readings[0].kind != "aug6"                     # no context: no aug6

def test_inversions():
    rs = analyse(["C/E", "G/D", "C"], parse_key("C"), CP).readings
    assert [r.inversion for r in rs] == [1, 2, 0]

def test_six_four_must_be_cadential():
    assert analyse(["C/G", "G7", "C"], parse_key("C"), CP).six_four_violations() == []
    assert analyse(["C", "F/C", "C"], parse_key("C"), CP).six_four_violations() == []    # pedal
    assert analyse(["C", "F/C", "Dm"], parse_key("C"), CP).six_four_violations() == [1]

def test_slash_chord_non_chord_bass():
    r = analyse(["C/D", "F/G", "C"], parse_key("C"), CP).readings[0]
    assert (r.root, r.bass, r.inversion) == ("C", "D", 0)

def test_enharmonic_respelling_same_figures():   # audit: D#-minor draft vs its Eb-minor respelling
    a = analyse(["D#m", "G#m", "A#7", "D#m"], parse_key("D#m"), CP).readings
    b = analyse(["Ebm", "Abm", "Bb7", "Ebm"], parse_key("Ebm"), CP).readings
    assert [r.figure for r in a] == [r.figure for r in b]
```

Expected figures for `common_tone` and `passing_dim` are our display convention (`ct°7`, `#i°7`); if music21's structured fields give a different degree for the passing chord, the implementer pins music21's degree in the figure and notes it in the commit body.

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_harmony.py -q` → FAIL.
- [ ] **Step 3: Implement** the kinds in the order given under *Interfaces* (passing_dim when stepwise → applied → aug6 → tritone_sub/backdoor → neapolitan → common_tone → mixture → mediant → picardy → chromatic).
- [ ] **Step 4: Run** — same command → PASS.
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/harmony.py tests/music_spec/test_harmony.py
git commit -m "feat(music): mixture, Neapolitan, augmented sixths, mediants, dim embellishments, Picardy, inversions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 8: Cadences on harmonic arrival (patterns over readings)

**Files:**
- Modify: `scripts/music_spec/styles.py` (`Cadence` becomes a pattern; `COMMON_PRACTICE` and `ELECTRO_SWING` cadences re-expressed)
- Modify: `scripts/music_spec/harmony.py` (`Progression.cadence_at`, `Progression.arrival`)
- Modify: `scripts/music_spec/staged.py` (`validate_harmony` cadence check only)
- Modify: `scripts/music_spec/score_spec.py` (the cadence block of `harmony_scores` only)
- Modify: `scripts/music_spec/staged_run.py` (`style_limits` reads the electro cadence qualities from the new pattern keys `arrival["quality"]` / `arrival["quality_major"]` instead of `Cadence.last_qualities` / `qualities`; brief text unchanged) (F4)
- Modify: `tests/music_spec/test_harmony.py`, `tests/music_spec/test_electro_swing.py` (cadence tests read the new fields)
- Create: `tests/music_spec/test_electro_brief.py` (`ELECTRO_BRIEF_BEFORE`, the literal output of `staged_run.style_limits(ELECTRO_SWING)` captured in Step 1 before any change, and `test_electro_brief_unchanged`; Tasks 13, 28 and 32 keep it passing)

**Interfaces:**
- Produces:
  - `Cadence(name: str, approach: dict | None, arrival: dict, skeleton_degrees: frozenset, needs: str)`, frozen; pattern keys: `degree` (int), `function` (str), `kind` (str or frozenset), `quality` (frozenset of `chord_quality` classes), `quality_major` (frozenset, used in a major key instead of `quality`). `Cadence.matches(approach: ChordReading | None, arrival: ChordReading, key: KeySpec) -> bool`.
  - `Progression.arrival(end: int) -> tuple[ChordReading | None, ChordReading]`: repeated readings of the same chord merged before taking the arrival and the approach (`G7 C | C` → (G7, C)).
  - `Progression.cadence_at(end: int, style) -> str | None`: the first of the style's cadences (dict order) that matches. For **reporting and the score only**: PAC and IAC have the same approach/arrival pattern (they differ only in `skeleton_degrees`, checked on the melody), so `cadence_at` can never return IAC (documented in its docstring).
  - Deleted: `Cadence.last`, `Cadence.prev`, `Cadence.last_qualities`, `Cadence.major_last_qualities`, `Cadence.qualities` (their one other reader, `staged_run.style_limits`, moves in this task).
- Re-expression must give identical stage verdicts on every snapshot set: PAC = approach function D, arrival degree 1 function T; IAC same arrival; HC arrival function D; PC approach S, arrival T; DC approach D, arrival degree 6; electro's PAC/IAC arrival `quality` `_ES_TONIC` with `quality_major` `_ES_TONIC_MAJOR`, HC arrival dominant quality. Picardy counts as a tonic arrival.
- `ELECTRO_SWING` also gets its first `chord_menu` entry here (F10): `MenuEntry("I7", "diatonic", "T", "blues-tonic seventh: the tonic with a flat seventh, stable", "Electro swing")`. Today's `Style.role` reads a tonic-rooted dominant seventh as T by root; without the entry the general rules read `C7` in C as chromatic colour, which would move electro blue-note verdicts (Task 9's `note_role` row and Task 13's validators). Adding it here, where the electro profile is re-expressed and the guard runs, keeps every later task on the old reading.
- `validate_harmony` keeps its message text (`"line N: a PAC needs …; the line ends X Y"`), now testing the **declared** cadence: `style.cadences[l["cadence"]].matches(approach, arrival, key)` with `(approach, arrival) = Progression.arrival(...)` on `analyse(line symbols, key, style, next_symbol=first symbol of next line)` (F4; never `cadence_at`, which would read every declared IAC as PAC). The score's cadence number uses `arrival` + the style's closing cadences: tonic arrival 0.7, + 0.3 when the approach matches a closing cadence, + 0.5 for a non-final HC (today's weights).

- [ ] **Step 1: Write the failing tests**

```python
def test_held_tonic_reads_as_pac():
    p = analyse(["G7", "C", "C"], parse_key("C"), CP)
    assert p.cadence_at(2, CP) == "PAC" and [r.symbol for r in p.arrival(2) if r] == ["G7", "C"]

def test_picardy_is_a_tonic_arrival():
    assert analyse(["G7", "C"], parse_key("Cm"), CP).cadence_at(1, CP) == "PAC"

def test_electro_minor_key_ends_on_major_tonic():
    assert analyse(["D7", "Gm6"], parse_key("Gm"), ES).cadence_at(1, ES) == "PAC"
    assert analyse(["G7", "Cm"], parse_key("C"), ES).cadence_at(1, ES) != "PAC"   # no minor tonic in major

def test_picardy_cadence_score(tmp_path):     # audit p1 "scores": a Picardy draft scored 0.0 before
    assert score_spec.harmony_scores(picardy_spec(tmp_path))["cadence"] >= 0.7

def test_declared_iac_checked_with_matches():   # F4: validate_harmony tests the declared name, not cadence_at
    p = analyse(["G7", "C"], parse_key("C"), CP)
    assert CP.cadences["IAC"].matches(*p.arrival(1), parse_key("C")) and p.cadence_at(1, CP) == "PAC"

def test_electro_tonic_seventh_reads_t():     # F10
    assert analyse(["C7"], parse_key("C"), ES).readings[0].function == "T"
```

- [ ] **Step 1b: Capture the electro brief before any change** — `$PY -I -c "from scripts.music_spec import staged_run, styles; print(repr(staged_run.style_limits(styles.ELECTRO_SWING)))"` on the unchanged tree; paste the printed literal into `tests/music_spec/test_electro_brief.py` as `ELECTRO_BRIEF_BEFORE` with `def test_electro_brief_unchanged(): assert staged_run.style_limits(ELECTRO_SWING) == ELECTRO_BRIEF_BEFORE`. It passes now and must keep passing after Step 3 (F4: captured here, not in Task 13, because Tasks 8, 13 and 28 each rewrite `style_limits`' inputs).
- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_harmony.py tests/music_spec/test_electro_swing.py -q` → FAIL.
- [ ] **Step 3: Implement** the pattern `Cadence`, the two `Progression` methods, the re-expressed profiles (with the electro `I7` menu entry), switch the two call sites, and move `staged_run.style_limits` to the new pattern keys.
- [ ] **Step 4: Run targeted tests and the guard**

Run: `$PY -I -m pytest tests/music_spec/test_harmony.py tests/music_spec/test_electro_swing.py tests/music_spec/test_electro_review.py tests/music_spec/test_electro_brief.py tests/music_spec/test_staged_v3.py tests/music_spec/test_style_regression.py -q`
Expected: PASS, except the snapshot test may fail on `drafts … cadence` numbers. Run `$PY -m scripts.music_spec.style_regression --diff`: only `harmony cadence` numbers may change, and only upwards (held tonic, Picardy); any stage verdict change is a bug in the re-expression — fix it, do not snapshot it.

- [ ] **Step 5: Record and rewrite the snapshot if numbers moved** — append the diff and one justification line per entry to `$SCORE_CHANGES` under *Harmony slice*, then `--write`.
- [ ] **Step 6: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/harmony.py scripts/music_spec/staged.py scripts/music_spec/score_spec.py scripts/music_spec/staged_run.py tests/music_spec/ docs/research/*-composer-fundamentals-score-changes.md
git commit -m "feat(music): cadences read on harmonic arrival as patterns over chord readings" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 9: Melody-rule primitives: note roles, chord scales, tendencies, non-chord tones, outer voices

**Files:**
- Modify: `scripts/music_spec/harmony.py`
- Create: `tests/music_spec/test_harmony_melody.py`

**Interfaces:**
- Produces (spec signatures):
  - `note_role(pitch: int, reading: ChordReading, key: KeySpec, style) -> str` in `chord_tone | extension | blue | scale | outside`; extension = the style's `extensions` for the reading's quality, or, when `style.chord_scales` is on (field added in Task 28; read with `getattr(style, "chord_scales", False)` until then), the chord scale's available tensions; blue = the style's `blue_notes` over a reading of function T or D.
  - `chord_scale(reading, key, style) -> tuple[frozenset[int], frozenset[int]]` (available, avoid): ii7 Dorian, V7 Mixolydian, V7/ii Mixolydian b13, V7/iii Phrygian dominant, Imaj7 Ionian (Lydian when the menu says so), subV7 Lydian dominant; avoid = the scale tones a minor ninth above a chord tone.
  - `@dataclass(frozen=True) class Tendency: pc: int; direction: int; reason: str`; `Progression.tendencies(i: int) -> list[Tendency]`: leading tone rises into a tonic arrival (only when `style.leading_tone_rises`); applied chord's third rises to its target's root; the seventh of every dominant-quality chord falls (also 9, 13, 7alt: closes handbook gap L6) when `style.seventh_falls`; aug6 outer tones resolve outward (no "seventh must fall" on a German sixth); b6 falls to 5 under mixture; b2 falls to the leading tone after a Neapolitan.
  - `nonchord_type(prev: int | None, pitch: int, nxt: int | None, held_from_previous_chord: bool) -> str` in `passing | neighbour | appoggiatura | escape | suspension | anticipation | unprepared`.
  - `@dataclass(frozen=True) class Motion: index: int; kind: str` (`parallel5 | parallel8 | hidden5 | hidden8 | outward`); `outer_voice_motion(melody: list[int], bass: list[int]) -> list[Motion]` via `voiceLeading.VoiceLeadingQuartet` over consecutive pairs.

- [ ] **Step 1: Write the failing tests**

```python
def test_note_role():
    g7 = read1("G7", "C")
    assert note_role(65, g7, C, CP) == "chord_tone" and note_role(69, g7, C, CP) == "scale"
    assert note_role(61, g7, C, CP) == "outside"
    assert note_role(63, read1("C7", "C", ES), C, ES) == "blue"      # C7 reads T through ES's I7 menu entry (Task 8, F10)

def test_chord_scales():
    avail, avoid = chord_scale(read1("Dm7", "C"), C, CP)
    assert {11} <= avail and 11 not in avoid                     # B is Dorian's 6th
    avail, _ = chord_scale(read_in(["A7", "Dm"], "C", 0), C, CP)
    assert 5 in avail                                            # V7/ii: Mixolydian b13 (F)

def test_tendencies():
    t = analyse(["D7", "G"], C, CP).tendencies(0)
    assert Tendency(6, +1, "the third of V7/V rises to G") in t                # F# up
    assert any(x.pc == 0 and x.direction == -1 for x in t)                      # the 7th (C) falls
    assert any(x.pc == 5 and x.direction == -1 for x in analyse(["G13", "C"], C, CP).tendencies(0))   # L6
    ger = analyse(["C", "Ab7", "G"], C, CP).tendencies(1)        # the aug6 context (F3): T before, V after
    assert not any("seventh" in x.reason for x in ger) and {(8, -1), (6, +1)} <= {(x.pc, x.direction) for x in ger}

def test_tritone_sub_seventh_may_fall():          # F3: the same symbols without a previous chord are subV7/V
    sub = {(x.pc, x.direction) for x in analyse(["Ab7", "G"], C, CP).tendencies(0)}
    assert (6, +1) not in sub and (6, -1) in sub   # Gb is a falling seventh here, never a rising augmented sixth

@pytest.mark.parametrize("prev,p,nxt,held,want", [(60, 62, 64, False, "passing"), (60, 62, 60, False, "neighbour"),
    (55, 62, 60, False, "appoggiatura"), (60, 62, 57, False, "escape"), (62, 62, 60, True, "suspension"),
    (60, 62, 62, False, "anticipation"), (55, 62, 67, False, "unprepared")])
def test_nonchord_type(prev, p, nxt, held, want):
    assert nonchord_type(prev, p, nxt, held) == want

def test_outer_voice_motion():
    assert [m.kind for m in outer_voice_motion([67, 69], [60, 62])] == ["parallel5"]
```

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_harmony_melody.py -q` → FAIL.
- [ ] **Step 3: Implement.** Anticipation = the note equals the next note and the next chord's tone (the caller passes that through `nxt`); the type table in the docstring. `Tendency.reason` is the instantiated sentence (`"the third of V7/V rises to G"`); Task 13's validator messages use these same sentences, so the generic forms listed there (`"the third of V7/x rises to x"`) are templates, not literal strings.
- [ ] **Step 4: Run** — same command → PASS.
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/harmony.py tests/music_spec/test_harmony_melody.py
git commit -m "feat(music): harmony melody rules — note roles, chord scales, tendencies, non-chord tones, outer voices" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 10: Declared keys per section in drafts (`Spec.keys`, sidecar `keys`, `[K:]`, lead sheet `key:`, G0)

**Files:**
- Modify: `scripts/music_spec/spec.py` (`Spec.keys`, `Spec.key_at`, `from_abc`, `attach_sidecar`, `load_draft`)
- Modify: `scripts/music_spec/compose.py` (`key:` after a `% section` line; writes `[K:<abc_key>]` and sidecar `keys`)
- Modify: `scripts/music_spec/score_spec.py` (G0 only)
- Create: `tests/music_spec/test_keys.py`

**Interfaces:**
- Consumes: `harmony.parse_key`, `KeySpec.abc_key`, `harmony.analyse` (pivot test).
- Produces:
  - `Spec.keys: list[tuple[float, KeySpec]]` (start in quarters); `Spec.key_at(t: float) -> KeySpec`; `Spec.key` stays the first ABC `K:` string (display).
  - Sidecar `"keys": [[time_q, "F dorian"], …]` (each name is `KeySpec.name`, read back with `parse_key`), written by `compose.build` whenever a key is modal or changes; absent → keys from the ABC `K:` fields (major/minor), exactly as today.
  - `spec.key_problems(spec: Spec) -> str | None`: G0's text: sidecar key whose `abc_key()` differs from the ABC `K:` at that time; a key change that is not at a section start and not at a line start after a pivot chord (diatonic in both keys); a key change inside a line. G0 returns it (replacing "N key change(s): the scorer assumes one key").

- [ ] **Step 1: Write the failing tests**

```python
def test_old_sidecar_reads_as_before():
    s = load_draft(REPO / "data/song_spec/drafts/umka_v3/v3_ru_c1.abc")
    assert s.keys == [(0.0, parse_key(s.key))] and s.key_at(10.0) == parse_key(s.key)

def test_lead_sheet_mode_roundtrip(tmp_path):
    spec = compose_and_load(tmp_path, LEAD_F_DORIAN)          # "key: F dorian" in the head
    assert "K:Cm" in spec.abc_text and spec.key_at(0) == KeySpec("F", "dorian")

def test_key_change_at_section_start_passes_g0(tmp_path):
    assert score_spec.gates(compose_and_load(tmp_path, LEAD_BRIDGE_IN_F))["G0_parse"] is None

def test_key_change_mid_line_fails_g0(tmp_path):
    assert "inside line" in score_spec.gates(compose_and_load(tmp_path, LEAD_MIDLINE_CHANGE))["G0_parse"]

def test_pivot_modulation_to_v_passes(tmp_path):
    assert score_spec.gates(compose_and_load(tmp_path, LEAD_PIVOT_TO_G))["G0_parse"] is None

def test_sidecar_abc_disagreement_named(tmp_path):
    assert "sidecar key" in score_spec.gates(load_with_bad_keys(tmp_path))["G0_parse"]
```

Fixture lead sheets live as module-level strings in the test file (8–16 bars each, C major or F dorian, `lyrics:` pointing at a short test lyric written to `tmp_path`).

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_keys.py -q` → FAIL.
- [ ] **Step 3: Implement.** `load_draft` is the only place that joins sidecar and ABC.
- [ ] **Step 4: Run targeted tests and the guard** — `$PY -I -m pytest tests/music_spec/test_keys.py tests/music_spec/test_scorer.py tests/music_spec/test_style_regression.py -q` → PASS, snapshot identical (no committed draft changes key; if `G0_parse` text changes for the scorer's existing key-change test, update that test's expected text and list it as a test change in `$SCORE_CHANGES`).
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/spec.py scripts/music_spec/compose.py scripts/music_spec/score_spec.py tests/music_spec/test_keys.py tests/music_spec/test_scorer.py docs/research/*-composer-fundamentals-score-changes.md
git commit -m "feat(music): declared keys per section through lead sheet, ABC, sidecar and G0" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 11: Scorers on readings: fair G3, chord-tone fit, outer parallels, key drift, phrase_check degrees

**Files:**
- Modify: `scripts/music_spec/score_spec.py` (G3, `harmony_scores` fit, new `outer_parallels`, `held_out_scores`)
- Modify: `scripts/music_spec/phrase_check.py` (`MAJ`/`MIN` deleted; `Song` carries a `KeySpec`; `degree`)
- Modify: `scripts/music_spec/phrase_corpus.py` (constructs `Song` with a `KeySpec`; music21 key → `parse_key`)
- Modify: `scripts/music_spec/spec.py` (delete `MAJOR`, `MINOR`, `Spec.scale`, `Spec.tonic`, `Spec.minor`; `Chord.triad` computed from intervals as today, kept as the YuE2 D.1 label)
- Modify: `scripts/music_spec/compare.py`, `scripts/music_spec/corrupt.py` (move to `key_at`)
- Modify: `scripts/music_spec/to_musicxml.py` (lines 42–43 read `spec.key` and `spec.minor`: minimal move to `spec.key_at(0)` (tonic and `is_minor_third`) so the suite stays green between Tasks 11 and 12; Task 12 adds mode support) (F6)
- Create: `tests/music_spec/test_scores_harmony.py`

**Interfaces:**
- Consumes: `Spec.key_at`, `analyse`, `note_role`, `outer_voice_motion`, `Progression.arrival`.
- Produces:
  - G3: a sung note is in context when `note_role(...) != "outside"` against the sounding chord's reading, **or** its pitch class is in `key_at(t).pcs`, **or** its pitch class is one of the style's blue notes in that key (`harmony.blue_pcs(key, style) -> frozenset[int]`: `style.blue_notes["minor" if key.is_minor_third else "major"]` as intervals above the key's tonic: the same data and the same lookup the old `Style.blue_pcs` did). The third clause keeps today's allowance for blue notes over S and colour chords, where `note_role` gives `blue` only over T/D readings; without it electro G3 shares could fall (F6). `IN_KEY_MIN = 0.80` unchanged. G3 numbers can only rise (spec *Testing*).
  - `Chord.triad` stays computed from the chord's intervals (spec amendment F26: the spec's "computed from the reading" needs a key the chord does not carry).
  - `harmony_scores` fit: `note_role in ("chord_tone", "extension", "blue")` (= today's `fits` for existing styles); new key `outer_parallels` (count of `parallel5`/`parallel8` motions of melody against chord bass at chord changes, per chord change) listed in `HELD_OUT` so means and totals do not change.
  - `ks_key` reference for a modal key: a window scores 1.0 when its estimate's diatonic collection equals the mode's (spec *What music21 does*); major/minor keys exactly as today.
  - `phrase_check.Song(name: str, key: KeySpec)`; `phrase_check.degree(song, midi) -> int | None` returns `d` when the alteration is 0, or in a minor key when `d == 7` and the alteration is +1; else None.

- [ ] **Step 1: Write the failing tests**

```python
OLD_MAJ = {0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7}
OLD_MIN = {0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7, 11: 7}
@pytest.mark.parametrize("key,table", [("C", OLD_MAJ), ("Cm", OLD_MIN), ("Eb", OLD_MAJ), ("F#m", OLD_MIN)])
def test_phrase_check_degree_unchanged(key, table):
    k = parse_key(key); t = pitch_class(k.tonic)
    song = phrase_check.Song("x", k)
    assert {pc: phrase_check.degree(song, 60 + (t + pc) % 12) for pc in range(12)} == {pc: table.get(pc) for pc in range(12)}

def test_g3_fair_in_key_share(tmp_path):    # audit p1/p3 cases, as literal lead sheets
    assert gates(secondary_dominant_melody(tmp_path))["G3_key"] is None       # was 50 %
    assert gates(mixture_melody(tmp_path))["G3_key"] is None                  # was 40 %
    assert gates(dorian_vamp(tmp_path))["G3_key"] is None                     # was 75 %
    assert "only" in gates(random_chromatic(tmp_path))["G3_key"]

def test_outer_parallels_reported_not_scored(tmp_path):
    s = score(parallel_fifths_draft(tmp_path))
    assert s["scores"]["harmony"]["outer_parallels"] > 0 and "outer_parallels" not in s["means"]
```

(blues G3 is tested in Task 31 once the `blues` profile exists.)

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_scores_harmony.py -q` → FAIL.
- [ ] **Step 3: Implement** and delete the old names; `rg "\.tonic\b|\.minor\b|\.scale\b|MAJOR|MINOR" scripts/music_spec scripts/music_symbolic` must show no `Spec` uses afterwards (KeySpec's own `.tonic` is fine).
- [ ] **Step 4: Run targeted tests and the guard** — `$PY -I -m pytest tests/music_spec -q`. Then `--diff`: allowed changes are G3 shares rising (never falling), `chord_tone_fit` rising where a note is an applied chord's tone, the new `outer_parallels` key, `key_drift` unchanged for major/minor drafts. Any fall or verdict change: stop and fix.
- [ ] **Step 5: Record** the diff with one line per change in `$SCORE_CHANGES`; `--write`.
- [ ] **Step 6: Commit**

```bash
git add scripts/music_spec/score_spec.py scripts/music_spec/phrase_check.py scripts/music_spec/phrase_corpus.py scripts/music_spec/spec.py scripts/music_spec/compare.py scripts/music_spec/corrupt.py scripts/music_spec/to_musicxml.py tests/music_spec/ docs/research/*-composer-fundamentals-score-changes.md
git commit -m "feat(music): scorers read chords through harmony — fair G3, outer parallels held out, modal key drift" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 12: Renderer and exporters on `KeySpec` (spelling, transposition, MusicXML key, ACE keyscale)

**Files:**
- Modify: `scripts/music_symbolic/score.py` (`FLAT_KEYS`, `FLAT_NAMES`, `SHARP_NAMES`, `pc_name` deleted; `transpose_key`, `transpose_chord`, `_shift_spec`, `build_song`, the outro chords use `KeySpec`)
- Modify: `scripts/music_spec/to_musicxml.py` (`to_score` key from `spec.key_at(0)`, with mode)
- Modify: `scripts/music_symbolic/guide.py` (`ace_keyscale`)
- Modify: `tests/music_symbolic/test_symbolic.py` (lines 51–57 call `transpose_key("Am", -7)` and `transpose_chord(c, -7, True, 0.0)` with the old string/bool signatures: move them to the `KeySpec` API, e.g. `str(transpose_key(parse_key("Am"), -7)) == "Dm"` and `transpose_chord(c, -7, parse_key("Dm"), 0.0)`, same expected chords; listed in `$SCORE_CHANGES` as a test change) (F5)
- Create: `tests/music_symbolic/test_keys_render.py`

**Interfaces:**
- Consumes: `KeySpec.transposed`, `KeySpec.spell`, `Spec.keys`.
- Produces: `score.transpose_key(key: KeySpec, semis: int) -> KeySpec`; `score.transpose_chord(c: Chord, semis: int, key: KeySpec, dt: float = 0.0) -> Chord` (root and bass respelled in the transposed key); `Song.form["key"]` keeps the `"F -> G"` string form, written with `KeySpec` names (`"F dorian -> G dorian"` for a mode); `guide.ace_keyscale(key: str) -> str`: `"<tonic> minor"` when the target key's `is_minor_third`, else `"<tonic> major"` (your call, spec gap).
- The outro for a modal key: `IVmaj7 → I` stays for major/minor; for a modal key the outro is the tonic chord held two bars.
- `_shift_spec` builds its result with `dataclasses.replace(spec, bpm=…, key=…, bars=…, notes=…, chords=…, sections=…, keys=…)` instead of the positional `Spec(...)` call (F5), so the fields added later (`meter_groups` Task 21, `timing` Task 22, `riff` Task 37) ride along unchanged; each of those tasks adds one assertion that its field survives `build_song`. `keys` is shifted here (`(t + dt, k.transposed(semis))`).

- [ ] **Step 1: Write the failing tests**

```python
def test_v3_build_keys_unchanged():          # every v3 draft: same form["key"] string and same chord names as before
    for abc in V3_DRAFTS:
        assert build_song(load_draft(abc)).form["key"] == EXPECTED_KEYS[abc.name]   # literal dict taken from the committed builds' score.json

def test_build_song_modal_key(tmp_path):
    song = build_song(dorian_draft(tmp_path), transpose=2)
    assert song.form["key"] == "F dorian -> G dorian" and song.spec.key_at(0) == KeySpec("G", "dorian")

def test_ace_keyscale():
    assert guide.ace_keyscale("Eb -> F") == "F major" and guide.ace_keyscale("Cm -> Dm") == "D minor"
    assert guide.ace_keyscale("F dorian -> G dorian") == "G minor"

def test_shift_spec_keeps_every_field(tmp_path):   # F5: dataclasses.replace, not a positional Spec(...)
    s = dorian_draft(tmp_path)
    out = build_song(s, transpose=2).spec
    assert {f.name for f in dataclasses.fields(out)} == {f.name for f in dataclasses.fields(s)}
    assert out.style == s.style and out.lyrics is s.lyrics
```

`EXPECTED_KEYS` comes from `exp_output/final_v3/builds/*/logs/score.json` `form.key` (copied as literals; builds are committed logs).

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_symbolic/test_keys_render.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — `$PY -I -m pytest tests/music_symbolic tests/ace_cover -q` → PASS (electro and nocturne build tests unchanged).
- [ ] **Step 5: Commit**

```bash
git add scripts/music_symbolic/score.py scripts/music_spec/to_musicxml.py scripts/music_symbolic/guide.py tests/music_symbolic/test_keys_render.py tests/music_symbolic/test_symbolic.py docs/research/*-composer-fundamentals-score-changes.md
git commit -m "feat(music): renderer, MusicXML and ACE keyscale read the declared key (modes included)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 13: Stage validators on readings; delete the hand-rolled harmony in `staged` and `styles`

**Files:**
- Modify: `scripts/music_spec/staged.py` (`validate_plan` key, `validate_harmony`, `validate_skeleton`, `validate_surface`, `assemble`; delete `key_of`, `degree`, `chord_roles`, `FLAT_KEYS`, `pitch_name`)
- Modify: `scripts/music_spec/styles.py` (delete `Style.roles`, `Style.role`, `Style.role_needs_quality`; `Style.chord_tones` and `Style.blue_pcs` move into `harmony.note_role`; electro's "bII7/bVII7 are dominants" becomes `chord_menu` entries `subV7` and `bVII7` with kinds `tritone_sub`/`backdoor` (joining the `I7` entry from Task 8), and its "dominant needs a seventh" becomes `MenuEntry`-free rule data `dominant_needs_seventh: bool`. `chord_menu` stays an override table: these entries decide readings, they do not limit which chords electro may use (that is `allowed_kinds`, Task 28, default everything) (F7))
- Modify: `scripts/music_spec/staged_run.py` (`style_limits` reads `chord_menu` and `dominant_needs_seventh`; the electro brief text unchanged: `test_electro_brief.py` from Task 8 is the check)
- Modify: `tests/music_spec/test_electro_swing.py`, `tests/music_spec/test_electro_review.py`, `tests/music_spec/test_scorer.py`, `tests/music_spec/test_push_rule.py` (role assertions become reading assertions)
- Modify: `tests/music_spec/test_styles.py` (lines 59 and 74–78 assert `Style.role_needs_quality` and `Style.chord_tones`, deleted here: rewrite them as `harmony.analyse`/`note_role` assertions with the same expected outcomes; listed in `$SCORE_CHANGES` as a test change) (F7)
- Create: `tests/music_spec/test_staged_harmony.py`

**Interfaces:**
- Consumes: everything from Tasks 3–9.
- Produces:
  - `plan.key` accepts every `parse_key` form; a plan line may carry `"key"` only on the first line of a section (your call, spec gap: the staged form of a section key); `staged.line_key(a: dict, i: int) -> KeySpec`.
  - `validate_harmony`: one `analyse` per line with `next_symbol` = next line's first chord; unreadable symbol → `"line N: cannot read a chord symbol (…)"` (today's text); an unconfirmed applied candidate → `"line N: " + unconfirmed_message(...)`; `start_on_tonic` reads `readings[0].function == "T" and degree == 1`; `six_four_violations` → `"line N: a second-inversion chord must be cadential (I6/4 before V), passing or over a pedal"` (common practice).
  - `validate_skeleton`: structural notes must have `note_role in ("chord_tone", "extension")`; the cadence's skeleton degree from `KeySpec.degree`.
  - `validate_surface`: a note with `note_role` other than chord tone/extension/blue is a non-chord tone; it must have a `nonchord_type` the style allows (common practice: all but `unprepared`; message names the type: `"line N, note K: an unprepared non-chord tone (leapt into and out of); …"`); tendencies from `Progression.tendencies` (messages keep today's wording for leading tone and seventh, add `"the augmented sixth resolves outward"`, `"b6 falls to 5"`, `"b2 falls to the leading tone"`, `"the third of V7/x rises to x"`).
  - `assemble` spells with `line_key(a, i).spell(midi)` and writes `key:` under the `% section` line where a section key is declared.
- Expected snapshot changes: none for any v3 "f" set or electro set stage verdict; pre-fix v3 plan-stage counts unchanged (spec *Testing*). Surface messages may change wording where they now name the device; list each.

- [ ] **Step 1: Write the failing tests** (audit p1 `validate_harmony`/`validate_surface` cases as literal artifacts)

```python
def test_secondary_dominant_line_passes():  assert validate_harmony(lines4, arts(["C A7 | Dm G7 | C"])) == []
def test_unconfirmed_applied_named():
    assert any("D7 is V7/V: it should go to G" in v for v in validate_harmony(lines4, arts(["C D7 | C"])))
def test_ger6_resolving_outward_passes():   assert validate_surface(lines4, ger6_arts()) == []   # old false flag gone
def test_seventh_of_g13_must_fall():        assert any("seventh of G13" in v for v in validate_surface(lines4, g13_arts(up=True)))
def test_section_key_only_at_section_start():
    assert any("key change goes at a section start" in v for v in validate_plan(lines8, plan_with_key_on_line(3)))
def test_aaba_bridge_in_iv_passes():        assert validate_harmony(lines_aaba, aaba_arts(bridge_key="F")) == []
def test_old_artifacts_read_as_before():    # an existing v3 artifact set: same verdicts as the snapshot
    assert {s: R.validate_set(V3F_SET)[s] for s in STAGES} == SNAP["validators"][str(V3F_SET.relative_to(REPO))]
# test_electro_brief_unchanged lives in test_electro_brief.py (literal captured in Task 8 Step 1b); it must still pass
```

(`test_aaba_bridge_in_iv` without the declared key, failing with the applied-target message, is in Task 31 once `jazz_standard` and `aaba_32` exist.)

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_staged_harmony.py -q` → FAIL.
- [ ] **Step 3: Implement** and delete; `rg "chord_roles|key_of|role_needs_quality|\.role\(|pitch_name|FLAT_KEYS|\b(st|style|ES|CP)\.(chord_tones|blue_pcs)\b" scripts tests` must print nothing (`harmony.blue_pcs` from Task 11 is the one allowed reader of the blue-note data).
- [ ] **Step 4: Run the music_spec suite and the guard** — `$PY -I -m pytest tests/music_spec -q`; `--diff`; apply the expected-changes rule above; stop on any stage verdict change of an "f" or electro set.
- [ ] **Step 5: Record** (`$SCORE_CHANGES`, one line per change, test changes listed separately) and `--write`.
- [ ] **Step 6: Commit**

```bash
git add scripts/music_spec/staged.py scripts/music_spec/styles.py scripts/music_spec/staged_run.py tests/music_spec/ docs/research/*-composer-fundamentals-score-changes.md
git commit -m "refactor(music): stage validators read chords through harmony; hand-rolled roles, degrees and key parser deleted" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 14: Annotated corpus (When in Rome subset) and the agreement floor

**Files:**
- Create: `docs/research/sources/2026-12-21-music-frameworks/when_in_rome/` (raw files + cards via `scripts/research/save_source.py`)
- Create: `tests/fixtures/when_in_rome/` (about 20 RomanText analyses + their scores if needed, `LICENSE` (CC BY-SA 4.0 text), `SOURCE.md` card: repo URL, commit, fetch date, file list, checksums)
- Create: `tests/music_spec/test_harmony_corpus.py`

**Interfaces:**
- Consumes: `analyse`, `parse_key`.
- Produces: `test_harmony_corpus.py::test_agreement_floor` with `FLOOR = <measured on first run, rounded down to 0.01>`; the subset is never imported by `scripts/` (a test asserts `rg when_in_rome scripts` is empty).
- Selection: tonal pieces with applied chords, mixture and augmented sixths (Bach chorales, Beethoven/Schubert lieder, a few piano sonata movements). The test reads each RomanText with music21 (allowed: tests read fixtures, `harmony` is not the parser here; the corpus chords are converted to our symbols by root + quality + bass and fed to `analyse` with the annotated key). Compared on chords the human labels applied, mixture or aug6: our `kind` and `target` vs theirs.

- [ ] **Step 1: Fetch and save — waits for Kirill's explicit yes (F24).** The fetch runs `scripts/research/save_source.py` against GitHub (a non-owner host), which the session's auto-mode rules say to confirm first. The implementer stops before this step and the controller asks Kirill (one question: "may Task 14 run `save_source.py` against the When in Rome GitHub repository for about 20 files?"). Nothing fetches these files any other way: no curl, `gh`, git clone, web-fetch agent or browser in place of `save_source.py`, and no copy from another checkout. On yes: fetch each file once with `save_source.py` (raw plus card, failed fetches recorded), then copy into `tests/fixtures/when_in_rome/` with the licence and card. Until the yes arrives, Steps 2–3 may proceed with the fixture *pending*: the test module skips with `pytest.skip("When in Rome fixture pending Kirill's fetch confirmation (plan Task 14, F24)", allow_module_level=True)` when `tests/fixtures/when_in_rome/SOURCE.md` is absent, and Task 14 is recorded in `progress.md` as open until Steps 1, 3 and 4 run on real files.
- [ ] **Step 2: Write the test** with `FLOOR = 0.0` and a print of the measured rate per kind.
- [ ] **Step 3: Run** — `$PY -I -m pytest tests/music_spec/test_harmony_corpus.py -q -s`; record the rates in `$SCORE_CHANGES` (*Harmony slice*, corpus line) and `progress.md`.
- [ ] **Step 4: Pin the floor** at the measured rate rounded down to 0.01; run again → PASS. (Only on real fixture files; a pending fixture leaves `FLOOR = 0.0` and the skip, and the slice gate in Task 17 lists Task 14 as open.) If the rate on applied chords is below 0.7, list the disagreeing chords in `exp_output/composer_fundamentals_build/corpus_disagreements.md` for the slice reviewer (do not tune rules to the corpus in this task).
- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/when_in_rome/ tests/music_spec/test_harmony_corpus.py docs/research/sources/2026-12-21-music-frameworks/ docs/research/*-composer-fundamentals-score-changes.md
git commit -m "test(music): When in Rome subset — harmony readings against human labels, floor pinned" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

With the fixture still pending, commit only `tests/music_spec/test_harmony_corpus.py` (message `test(music): When in Rome agreement test, fixture pending fetch confirmation`) and make the full commit above once Steps 1, 3 and 4 have run.

### Task 15: Theory as algebra: handbook glossary and the harmony property tests

**Files:**
- Modify: `docs/research/2026-12-20-composing-process-handbook.md` (new section *Theory as algebra* after *How chords resolve*: the comparison's *Glossary: device names as algebra*, plus the design's vocabulary terms, each with its formula and a column naming its property test)
- Create: `tests/music_spec/test_theory_properties.py`
- Modify: `docs/CHANGELOG.md`

**Interfaces:**
- Consumes: `parse_key`, `KeySpec`, `analyse`, `m21_chord`.
- Produces: property tests over all 15 spelled major keys and their minors (plain parametrisation): modes as translations of the Ionian window on the line of fifths (Lydian [0,6] … Locrian [-6,0]); aug6 ≡ dom7 mod 12 and differs in spelling (A6 = +10 fifths, m7 = −2); `V/x` root = root(x) + 1 fifth and reads V in x's key; subV7's third and seventh = V7's seventh and third mod 12; Neapolitan root = tonic − 5 fifths with its third in the bass; Picardy third +4 fifths where the minor window holds −3; transposition invariance of `analyse` (figures, kinds, targets) under every interval and under enharmonic respelling of key and chords. Meter and swing properties are added in Tasks 26 and 35.

- [ ] **Step 1: Write the tests** (`fifths(name) -> int` helper inside the test file, from music21 `Pitch.alter` and letter).
- [ ] **Step 2: Run** — `$PY -I -m pytest tests/music_spec/test_theory_properties.py -q`. A failure is a finding in `harmony` (fix there, with a regression test in `test_harmony.py`), never a weakened property.
- [ ] **Step 3: Write the glossary section**; Kirill reviews the formulas (note it in the commit body).
- [ ] **Step 4: Commit**

```bash
git add tests/music_spec/test_theory_properties.py docs/research/2026-12-20-composing-process-handbook.md docs/CHANGELOG.md
git commit -m "docs(music): theory as algebra — glossary with property tests for keys, modes and chromatic devices" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 16: MusicXML round trip checks declared keys and chord readings

**Files:**
- Modify: `scripts/music_spec/to_musicxml.py` (`to_score` writes a key signature per declared key with its mode; `check_roundtrip` compares keys and readings)
- Create: `tests/music_spec/test_roundtrip.py` (F25: this task creates it; Task 26 extends it)
- Modify: `scripts/music_symbolic/score.py` (`write_musicxml` keeps returning `check_roundtrip`'s raising problems and also returns `roundtrip_readings`) and `scripts/music_symbolic/build.py` (`stage_score` writes those into `score.json` as `"roundtrip_readings"`)

**Interfaces:**
- Produces: `check_roundtrip(spec, path) -> list[str]` additionally reports `"key at q{t}: declared {k}, read {k2}"` (these raise in the score stage like today's problems); new `roundtrip_readings(spec, path) -> list[str]` gives `"chord {i}: declared {figure}, read {figure2}"` (re-import with music21, chords rebuilt from the exported pitches and analysed with `analyse` under the declared key). Severity (F20): the reading comparison is **reported, not raised**, in `score.json["roundtrip_readings"]`, because the chord symbols travel in the sidecar and MusicXML may drop a 13th's tensions; it becomes a raising check only after it is empty on the 10 v3 and 3 electro drafts (record the count in `progress.md`; switching it to raise is a later, separate decision).

- [ ] **Step 1: Failing test** — a two-section draft (C major, then F) and a Dorian draft round-trip with `check_roundtrip(...) == []`; a doctored export (key signature removed) gives a `key at` line; `roundtrip_readings` of the Dorian draft is a list (empty or naming chords), never an exception.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_roundtrip.py -q` → FAIL; implement; run → PASS; `$PY -I -m pytest tests/music_symbolic -q` → PASS (the score stage raises on key round-trip problems, so every existing build test is the guard; reading differences only appear in `score.json`).
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/to_musicxml.py scripts/music_symbolic/score.py scripts/music_symbolic/build.py tests/music_spec/test_roundtrip.py
git commit -m "feat(music): MusicXML round trip checks declared keys and chord readings" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 17: Harmony score-change report and slice gate

**Files:**
- Modify: `scripts/music_spec/style_regression.py` (`verdict_table`, `--table`)
- Modify: `tests/music_spec/test_style_regression.py` (`test_verdict_table_rows`) (F25)
- Modify: `$SCORE_CHANGES` (*Harmony slice* closed)
- Modify: `exp_output/composer_fundamentals_build/progress.md`

**Interfaces:**
- Produces: `style_regression.verdict_table(old: dict, new: dict, drafts: list[str]) -> str` (markdown: draft, pass before/after, failing gates before/after, group means before/after, changed scores) and CLI `--table --against REV` printing it for the 10 `data/song_spec/drafts/umka_v3/*.abc` and 3 `exp_output/electro_swing/acceptance/drafts/*.abc`. Reused by Tasks 27, 34, 41.

- [ ] **Step 1: Failing test** `test_verdict_table_rows` — 13 rows for the guard set, a changed score shown as `0.50 → 0.70`.
- [ ] **Step 2: Implement; run** `$PY -I -m pytest tests/music_spec/test_style_regression.py -q` → PASS.
- [ ] **Step 3: Write the report** — `$PY -m scripts.music_spec.style_regression --table --against <harmony slice-start rev>` and `--diff --against <same>` into *Harmony slice*; check every changed entry has a justification line (add missing ones; an unjustifiable change is a bug to fix before the gate); add the corpus rate (or, if Task 14's fetch is still waiting for Kirill, say so: the slice closes with Task 14 open). Expected: G3 only up, cadence only up, no stage verdict change of v3 "f" or electro sets.
- [ ] **Step 4: Slice gate** — `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` → all pass (count ≥ 515 + new). Record count and time in progress.md. A fresh reviewer reads the slice diff with the handbook's review brief.
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/style_regression.py tests/music_spec/test_style_regression.py docs/research/*-composer-fundamentals-score-changes.md exp_output/composer_fundamentals_build/progress.md
git commit -m "docs(music): harmony slice score-change report — before/after verdicts of the guard set" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

# Meter and rhythm slice

### Task 18: `meter.Metre` on our five-level scale, checked against music21

**Files:**
- Create: `scripts/music_spec/meter.py`
- Create: `tests/music_spec/test_meter.py`

**Interfaces:**
- Produces (spec *Interface of `meter`*):
  - `class Metre(ts: str, groups: str | None = None)`, **the constructor itself is cached** (F12): `__new__` looks the pair `(ts, groups)` up in a module-level dict and returns the existing instance; `__init__` returns at once when the instance is already built. So `Metre("4/4") is Metre("4/4")`, and `rhythm_feasible`'s inner loop and every caller may call the constructor freely (pattern measured in pre-flight probe q6: three calls, two builds). A plain class, not a frozen dataclass (`__init__` runs again on the cached instance). No separate `Metre.of`.
  - Attributes `ts`, `groups`, `bar_quarters: Fraction`, `beat_quarters: tuple[Fraction, ...]` (the bar's beat lengths in order), `group_starts: tuple[Fraction, ...]`, `beat0: Fraction` (= `beat_quarters[0]`).
  - Scalar beat accessors for the callers that did `dur / beat` or `n * beat` with today's `Spec.beat_length` (F12): `beat_at(pos) -> Fraction` (length of the beat containing bar-relative `pos`) and `next_beat(pos) -> Fraction` (the first beat start strictly after `pos`; `bar_quarters` when none is left). For every meter whose beats are equal (all ungrouped meters) `beat_at` is the constant `Spec.beat_length` gave, and `next_beat` equals today's `bstart + (floor(pos / beat) + 1) * beat`.
  - `weight(pos: Fraction | float) -> float` (bar-relative; `pos % bar_quarters`); `is_beat(pos) -> bool` (`weight >= 0.5`); `is_downbeat(pos) -> bool` (`== 1.0`); `ace_timesignature() -> tuple[str, str]`.
  - Accepted signatures (F12, with the yue2 finding in *Spec gaps found while planning*):
    - **Ungrouped (`groups=None`): any `n/2`, `n/4` or `n/8` with `n >= 1`**, weighted by the *legacy rule* = today's `Spec.metric_weight` and `Spec.beat_length` exactly: beat 1.5 for `n/8` with `n % 3 == 0 and n > 3` and for `3/8`; 0.5 for every other `n/8` (`2/8`, `4/8`, `5/8`, `7/8`); `4/d` otherwise; downbeat 1; mid-bar 0.75 when the bar has an even number of beats, at least 4; beats 0.5; divisions (half a beat, a third for 1.5-quarter beats) 0.25; else 0.125. This covers the five allowed meters and the meters the tracked yue2 drafts use (`1/4`, `3/8`, `5/8`, `7/8`, `9/8`), so `7/8` and `9/8` without groups read exactly as today (7/8: seven eighth beats; 9/8: three dotted-quarter beats), and `3/8` keeps one beat of 1.5, `2/8` and `5/8` eighth beats of 0.5.
    - **Grouped: exactly the six forms** `GROUPINGS = {"5/4": ("3+2", "2+3"), "7/8": ("2+2+3", "3+2+2"), "7/4": ("4+3",), "9/8": ("2+2+2+3",)}`, weighted by the group rule below. Group starts are beats: in `/8` groupings `beat_quarters` has one entry per group (2 eighths = 1, 3 eighths = 3/2), in `/4` groupings one per quarter.
    - `ValueError` naming the accepted forms ("any n/2, n/4, n/8 without groups; with groups: 5/4 as 3+2 or 2+3, 7/8 as 2+2+3 or 3+2+2, 7/4 as 4+3, 9/8 as 2+2+2+3") for an unparsable signature, a denominator other than 2, 4, 8, or a grouping not listed for that signature. Which meters a *style* allows is `Style.meters` / `Style.meter_groups` (validators), not `Metre`.
  - `hyper_weight(bar_index: int, group_bars: int = 4) -> float`: 1.0 on the group's first bar, 0.75 on its middle bar (group of 4), else 0.5.
- Table rule (spec *Interface of `meter`* + builder check): built once per metre on a grid of 1/12 quarter. Ungrouped: the legacy rule (copied from `Spec.metric_weight`; do not map music21 levels in order). Every beat, division and mid-bar position of an `n/2`, `n/4` or `n/8` bar lies on the 1/12 grid, so the table equals the legacy rule everywhere, off-grid positions included (pre-flight probe q8: zero mismatches against today's `Spec.metric_weight` on a 1/48 grid, and the same `beat_length`, for 2/4, 3/4, 4/4, 6/8, 12/8, 1/4, 2/8, 3/8, 4/8, 5/8, 7/8, 9/8, 2/2). Grouped: downbeat 1; first group start after the downbeat 0.75; other group starts 0.5; beats inside groups 0.5 (quarter beats for `/4`, the eighth group members are divisions 0.25 for `/8`); divisions 0.25; else 0.125. Off-grid or float positions: the grid point within 1e-6 if any, else 0.125.
- Check against music21 (pre-flight probes q3/q4, `beatStrength` of notes in a `stream.Measure`): **strict rank equivalence on the sixteenth grid** for the five old meters and `5/4` as 3+2 and 2+3 (measured: zero disagreeing pairs); **no inversion** (never ours a<b where music21 says a>b) on both the sixteenth and the 1/12 grid for all eleven (measured: zero inversions). Strict equivalence cannot hold for `7/8`, `9/8` groupings (the spec's 0.75 secondary group start splits music21's tie of all group starts at 0.5), `4+3/4` (music21 subdivides the four-group 2+2) or on the 1/12 grid for 2/4, 3/4, 6/8 (music21 has a level below our 0.125 floor at triplet positions); this is the spec amendment recorded in Task 1.
- `ace_timesignature`: 2/4 → ("2", "in 2/4"), 3/4 → ("3", "in 3/4"), 4/4 → ("4", ""), 6/8 → ("6", "in 6/8"), 12/8 → ("4", "in 12/8"); grouped meters → number of groups (`len(group_starts)`) when 2, 3, 4 or 6, else "4"; other ungrouped meters → number of beats (`len(beat_quarters)`) when 2, 3, 4 or 6, else "4"; words `"in 5/4"` etc. (an ungrouped `7/8` gives "4", `9/8` gives "3").

- [ ] **Step 1: Write the failing tests**

```python
OLD = ("2/4", "3/4", "4/4", "6/8", "12/8")
LEGACY = ("1/4", "2/8", "3/8", "4/8", "5/8", "7/8", "9/8")       # the yue2 drafts' meters and their neighbours
GROUPED = (("5/4", "3+2"), ("5/4", "2+3"), ("7/8", "2+2+3"), ("7/8", "3+2+2"), ("7/4", "4+3"), ("9/8", "2+2+2+3"))
ALL_METERS = tuple((ts, None) for ts in OLD) + GROUPED
STRICT = tuple((ts, None) for ts in OLD) + (("5/4", "3+2"), ("5/4", "2+3"))

@pytest.mark.parametrize("ts", OLD + LEGACY)
def test_ungrouped_meters_reproduce_spec_metric_weight(ts):
    old = OLD_GRIDS[ts]   # literal {Fraction pos: weight} on the 1/12 grid, generated once from today's
                          # Spec.metric_weight (before Task 19 removes its body) and pasted; not computed at test time
    m = Metre(ts)
    assert {p: m.weight(p) for p in old} == old

@pytest.mark.parametrize("ts,beat", [("4/4", 1), ("6/8", F(3, 2)), ("12/8", F(3, 2)), ("3/8", F(3, 2)), ("2/8", F(1, 2)),
                                     ("4/8", F(1, 2)), ("5/8", F(1, 2)), ("7/8", F(1, 2)), ("9/8", F(3, 2)), ("1/4", 1)])
def test_beat_at_equals_old_beat_length(ts, beat):          # old Spec.beat_length values, incl. test_scorer.py:270's
    assert Metre(ts).beat_at(0) == beat and Metre(ts).beat0 == beat

def test_beat_accessors_grouped_and_next_beat():
    m = Metre("7/8", "2+2+3")
    assert m.beat_quarters == (1, 1, F(3, 2)) and m.beat_at(F(1, 2)) == 1 and m.beat_at(F(5, 2)) == F(3, 2)
    assert m.next_beat(F(5, 2)) == F(7, 2) and Metre("4/4").next_beat(F(7, 2)) == 4 and Metre("4/4").next_beat(1) == 2

def test_constructor_is_cached():
    assert Metre("4/4") is Metre("4/4") and Metre("5/4", "3+2") is not Metre("5/4", "2+3")

@pytest.mark.parametrize("ts,groups", STRICT)
def test_rank_equivalent_to_music21(ts, groups):
    ours, theirs = grid(Metre(ts, groups), F(1, 4)), m21_beatstrength_grid(ts, groups, F(1, 4))   # sixteenth grid
    assert all((ours[a] < ours[b]) == (theirs[a] < theirs[b]) for a in ours for b in ours)

@pytest.mark.parametrize("step", [F(1, 4), F(1, 12)])
@pytest.mark.parametrize("ts,groups", ALL_METERS)
def test_never_inverts_music21(ts, groups, step):
    ours, theirs = grid(Metre(ts, groups), step), m21_beatstrength_grid(ts, groups, step)
    assert not [(a, b) for a in ours for b in ours if ours[a] < ours[b] and theirs[a] > theirs[b]]
# m21_beatstrength_grid: a music21 stream.Measure with the TimeSignature ("3+2/4" for groups) and notes of
# quarterLength = step; returns {offset: note.beatStrength} (as in preflight_probes/q3_meter_groups.py)

def test_grouped_meters():
    m = Metre("5/4", "3+2"); assert m.weight(3) == 0.75 and m.weight(1) == 0.5 and m.group_starts == (0, 3)
    m = Metre("7/8", "2+2+3"); assert [m.is_beat(Fraction(k, 2)) for k in range(7)] == [1, 0, 1, 0, 1, 0, 0]

def test_weight_float_and_off_grid():
    assert Metre("4/4").weight(0.3333333) == Metre("4/4").weight(Fraction(1, 3)) and Metre("4/4").weight(0.1) == 0.125

def test_ace_timesignature():
    assert [Metre(*x).ace_timesignature()[0] for x in [("2/4",), ("3/4",), ("4/4",), ("6/8",), ("12/8",),
            ("5/4", "3+2"), ("7/8", "2+2+3"), ("7/4", "4+3"), ("9/8", "2+2+2+3")]] == \
        ["2", "3", "4", "6", "4", "2", "3", "2", "4"]

def test_unknown_meter():
    with pytest.raises(ValueError, match="5/4"): Metre("11/16")          # denominator 16 is not accepted
    with pytest.raises(ValueError, match="2\\+2\\+3"): Metre("7/8", "3+3+1")
    with pytest.raises(ValueError, match="n/4"): Metre("x/4")
```

- [ ] **Step 2: Run to verify they fail** — `$PY -I -m pytest tests/music_spec/test_meter.py -q` → FAIL.
- [ ] **Step 3: Implement** (music21 imported lazily, only for `Metre`'s `TimeSignature`/`barDuration`/`beatSequence` and the property tests' comparison; exceptions → `ValueError`).
- [ ] **Step 4: Run** → PASS (also `test_theory_boundary.py`).
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/meter.py tests/music_spec/test_meter.py
git commit -m "feat(music): meter.Metre — five-level weights by rule, checked against music21, grouped meters" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 19: Move every weight, beat and meter caller to `meter`

**Files:**
- Modify: `scripts/music_spec/spec.py` (`Spec.metric_weight(t)` finds the bar and asks its `Metre`; `beat_length` deleted; `Spec.bars` third item stays `(n, d)`, plus `Spec.metre_at(t) -> Metre` (`Metre(f"{n}/{d}", groups)`), `Spec.beat_at(t) -> float` (`float(metre.beat_at(t - bar_start))`) and `Spec.next_beat(t) -> float` (`bar_start + float(metre.next_beat(t - bar_start))`))
- Modify: `scripts/music_spec/styles.py` (delete `METERS`, `weight`, `felt`, `felt_position`; `Style.meters` stays a frozenset of meter names, its default rewritten as the literal `frozenset({"2/4", "3/4", "4/4", "6/8", "12/8"})` because `frozenset(METERS)` goes with `METERS` (F12))
- Modify: `scripts/music_spec/meter.py` (`felt`, `felt_position` moved in, same meaning, positions in quarters; `bar_quarters_of(ts) -> Fraction`; `METER_ORDER`, the display order of the old `METERS` keys)
- Modify: `scripts/music_spec/staged.py` (`METERS[m] / 4` (eighths) → `2 * Metre(m).bar_quarters`; `beat_eighths` → `2 * Metre(m).beat0`; `weight(x, meter)` → `Metre(meter).weight` in eighths converted to quarters at the call; `rhythm_feasible`/`min_pushes` keep their eighth/half-eighth grid and call the cached constructor)
- Modify: `scripts/music_spec/staged_run.py` (lines 130 and 188 list the style's meters in `METERS`' order: they iterate `meter.METER_ORDER = ("2/4", "3/4", "4/4", "6/8", "12/8")` filtered by `st.meters`, so the brief text is unchanged and `test_electro_brief.py` still passes), `phrase_check.py` (lines 122, 131, 253), `align.py` (44), `relyme_score.py` (216), `score_spec.py` (192, 292): every `spec.beat_length(...)` of the bar's meter at time `t` becomes the scalar `spec.beat_at(t)`, and `score_spec`'s next-beat arithmetic (lines 291–293) becomes `spec.next_beat(n.onset)` — never the tuple `beat_quarters` (F12)
- Modify: `tests/music_spec/test_styles.py` (the `METERS` assertions become `Style.meters` + `Metre.bar_quarters`), `tests/music_spec/test_push_rule.py`, `tests/music_spec/test_electro_swing.py`, `tests/music_spec/test_electro_review.py` (`felt_position` from `meter`), `tests/music_spec/test_scorer.py` (line 270's `beat_length` test → `Metre("4/8").beat_at(0) == 0.5 and Metre("3/8").beat_at(0) == 1.5 and Metre("6/8").beat_at(0) == 1.5`)
- Create: `tests/music_spec/test_meter_source.py` (`test_meter_is_the_only_weight_source`)

**Interfaces:**
- Consumes: `Metre`.
- Produces: `meter.felt(onset, next_onset, push_offsets, weight_at) -> float` and `meter.felt_position(onset_q, next_onset_q, ts: str, style, groups: str | None = None) -> float` (quarters). `staged` re-exports `felt_position` for its callers. 3/8, 2/8, 5/8 (and every other ungrouped signature) keep `beat_length`'s old values through `Metre.beat_at` (Task 18's legacy rule).

- [ ] **Step 1: Write the failing test** — `test_meter_is_the_only_weight_source` (F12: a check that can pass): a Python test that scans `scripts/music_spec/*.py` except `meter.py` for the regex `\bdef (weight|felt|felt_position)\(|\bMETERS\b|\bbeat_length\b|\bbeat_eighths\b` and asserts the hits equal the allow-list `{("phrase_corpus.py", "def weight(n) -> float:")}` — `phrase_corpus.weight` weights corpus notes from music21's own `n.beat` (an existing edge use, spec *Boundaries*), not our scale. `Spec.metric_weight`, `Spec.felt_onsets` and `felt_pitch_onsets` do not match the regex (word boundaries), so they need no exception. Plus the moved tests updated to import from `meter`.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec -q` → the new test FAILS.
- [ ] **Step 3: Implement** the moves. `styles.weight` and `Spec.metric_weight` disagreed below the thresholds (d2): the validators now read `Metre.weight`, which equals the old `Spec.metric_weight`; verify no verdict moves.
- [ ] **Step 4: Run the music_spec suite and the guard** → PASS; `--diff` must be empty, including the `feasibility` grid and the 19 yue2 drafts in odd meters (they score through the legacy rule). Any difference: stop, fix.
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/ tests/music_spec/
git commit -m "refactor(music): weights, beats and the push rule come from meter.Metre; styles.weight and METERS deleted" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 20: Syncopation as a measure and as style data

**Files:**
- Modify: `scripts/music_spec/meter.py` (`Syncopation`, `syncopations`, `offbeat_held`)
- Modify: `scripts/music_spec/styles.py` (`SyncopationRules` dataclass; `Style.syncopation`; `push_offsets`, `max_push_share`, `max_short_share`, `max_equal_run` move into it with today's values, and the old top-level fields are deleted)
- Modify: `scripts/music_spec/score_spec.py` (`rhythm_scores` `syncopation` counted with `meter.offbeat_held` — today's definition — minus named-pattern occurrences; band from the style)
- Modify: callers of the four moved fields (`staged.py`, `spec.py`, `score_spec.py`, `staged_run.py`, `style_regression.feasibility_grid`, tests)
- Create: `tests/music_spec/test_syncopation.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Syncopation: onset: Fraction; crossed: Fraction; size: float` (size = weight(crossed) − weight(onset)).
  - `syncopations(onsets_durations: list[tuple[Fraction, Fraction]], metre_at: Callable[[Fraction], tuple[Fraction, Metre]], named_patterns: tuple = ()) -> list[Syncopation]`: Longuet-Higgins & Lee: a note (onset, dur) held across a stronger position (the strongest position strictly inside it); `metre_at(t)` returns `(bar start, Metre)`; positions inside a named pattern occurrence are not charged (an occurrence = consecutive notes whose durations in eighths equal the pattern, starting on a beat). This is the **general measure, for reporting and named-pattern exemption**; the score does not use it (F14, below).
  - `offbeat_held(onset: Fraction, dur: Fraction, bar_start: Fraction, metre: Metre) -> bool`: today's scoring rule, moved verbatim from `score_spec.rhythm_scores`: `metre.weight(onset - bar_start) <= 0.25 and onset + dur > bar_start + metre.next_beat(onset - bar_start)`.
  - `@dataclass(frozen=True) class SyncopationRules: push_offsets: tuple = (); max_push_share: float = 0.0; named_patterns: tuple = (); band: tuple[float, float] = (0.05, 0.3); max_short_share: float = 0.2; max_equal_run: int = 4; sixteenth_density: tuple[float, float] | None = None`. Named pattern = tuple of durations in eighths, e.g. `("tresillo", (3, 3, 2))`. `push_offsets` stays in eighths (today's unit).
  - Score (F14): `syncopation` = 0.5 when the share is 0, else `0.5 + 0.5 * band(share, *style.syncopation.band, 0.2)`, where the share counts notes with `offbeat_held` — **today's definition** (onset weight ≤ 0.25 and held past the next beat) — excluding pushed stressed syllables (as today) and notes inside a named-pattern occurrence (none in common practice and electro, whose `named_patterns` is `()`). It is not the Longuet-Higgins & Lee count: that measure also charges a beat note held across a stronger beat (beat 2 held over the mid-bar), so it would move every common-practice share and leave the (0.05, 0.3) band uncalibrated. With today's definition and today's band the guard stays empty. Switching the score to the full measure is a deliberate score change for Kirill to rule on, with the band recalibrated, not part of these slices.

- [ ] **Step 1: Write the failing tests** (numbers computed in pre-flight probe q5 on today's 4/4 weights: downbeat 1, mid-bar 0.75, beats 0.5, eighths 0.25)

```python
at44 = lambda t: (F(int(t // 4) * 4), Metre("4/4"))
def tresillo_bar(): return [(F(0), F(3, 2)), (F(3, 2), F(3, 2)), (F(3), F(1))]   # 3 + 3 + 2 eighths

def test_tresillo_named_not_charged():
    assert syncopations(tresillo_bar(), at44, (("tresillo", (3, 3, 2)),)) == []
    s = syncopations(tresillo_bar(), at44)   # one: the note at 1.5 (0.25) held across the mid-bar 2.0 (0.75)
    assert [(x.onset, x.crossed, x.size) for x in s] == [(F(3, 2), 2, 0.5)]
def test_push_onto_beat():          # (3.5, 1) crosses the next downbeat 4.0: 1.0 - 0.25
    assert [(s.crossed, s.size) for s in syncopations([(F(7, 2), F(1))], at44)] == [(4, 0.75)]
def test_held_offbeat():            assert syncopations([(F(1, 2), F(1))], at44)[0].crossed == 1
def test_rest_broken_offbeat():     assert syncopations([(F(1, 2), F(1, 2)), (F(3, 2), F(1, 2))], at44) == []
def test_beat_held_over_mid_bar_reported_not_scored():   # LHL charges it (0.5 -> 0.75); the score does not
    assert [(s.crossed, s.size) for s in syncopations([(F(1), F(2))], at44)] == [(2, 0.25)]
    assert offbeat_held(F(1), F(2), F(0), Metre("4/4")) is False
def test_score_rule_is_todays():
    assert [offbeat_held(on, d, F(0), Metre("4/4")) for on, d in tresillo_bar()] == [False, True, False]
    assert offbeat_held(F(7, 2), F(1), F(0), Metre("4/4")) is True
def test_push_only_line_style_dependent():   # audit p2 validate_rhythm: fits only with pushes
    assert validate_rhythm(lines, PUSH_ONLY_ARTS_ES) == [] and validate_rhythm(lines, PUSH_ONLY_ARTS_CP)
def test_common_practice_rules_unchanged():
    sr = COMMON_PRACTICE.syncopation
    assert (sr.push_offsets, sr.max_push_share, sr.max_short_share, sr.max_equal_run) == ((), 0.0, 0.2, 4)
```

- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_syncopation.py -q` → FAIL.
- [ ] **Step 3: Implement** and move the fields. Then check the old names are gone (C7): `rg -n "\.(push_offsets|max_push_share|max_short_share|max_equal_run)\b" scripts tests | rg -v "syncopation\.(push_offsets|max_push_share|max_short_share|max_equal_run)"` prints nothing (only `SyncopationRules`' own field definitions may remain, and they do not match the dotted pattern).
- [ ] **Step 4: Run the music_spec suite and guard** — `--diff` must be empty: the score keeps today's definition, so any change is a bug in the move (fix it; do not snapshot it).
- [ ] **Step 5: Commit**

```bash
git add scripts/music_spec/ tests/music_spec/ docs/research/*-composer-fundamentals-score-changes.md
git commit -m "feat(music): syncopation measure (held across a stronger position, reported) and per-style syncopation rules" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 21: Grouped and odd meters through plan, lead sheet and sidecar

**Files:**
- Modify: `scripts/music_spec/styles.py` (`Style.meter_groups: dict = field(default_factory=dict)`: meter → allowed groupings; a `{}` literal default raises `ValueError` at class creation on Python 3.12, pre-flight probe q6 (F15))
- Modify: `scripts/music_spec/staged.py` (`validate_plan` accepts `meter` plus optional `meter_groups`; feasibility and rhythm use `Metre(meter, groups)`)
- Modify: `scripts/music_spec/compose.py` (`groups:` head line; sidecar `meter_groups`)
- Modify: `scripts/music_spec/spec.py` (`Spec.meter_groups: list[tuple[float, str | None]]`; `load_draft` joins; `metre_at` uses it)
- Modify: `scripts/music_spec/score_spec.py` (G0: sidecar groups that do not sum to the ABC bar)
- Create: `tests/music_spec/test_meter_staged.py`

**Interfaces:**
- Produces: plan `{"meter": "5/4", "meter_groups": "3+2"}`; a meter/grouping outside `Style.meters`/`Style.meter_groups` → `"meter must be one of … in the X style"` (today's text, groupings listed); `Spec.metre_at(t) -> Metre`. A draft without `meter_groups` reads as today.

- [ ] **Step 1: Failing tests** — `test_plan_accepts_5_4_with_groups_where_allowed` (a test style with `meters={"5/4"}`, `meter_groups={"5/4": ("3+2",)}`); `test_plan_rejects_5_4_in_common_practice`; `test_sidecar_groups_roundtrip` (lead `meter: 5/4`, `groups: 3+2` → `M:5/4` in the ABC, `metre_at(0).group_starts == (0, 3)`); `test_g0_names_bad_groups`; `test_groups_survive_build_song` (the 5/4 draft's `build_song(...).spec.meter_groups` equals the loaded draft's: `_shift_spec` uses `dataclasses.replace` since Task 12, F5). A grouping the style allows must also be one `Metre` accepts (Task 18's `GROUPINGS`); `check_profile` (Task 28) enforces it.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_meter_staged.py -q` → FAIL; implement; run → PASS; guard `--diff` empty.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/staged.py scripts/music_spec/compose.py scripts/music_spec/spec.py scripts/music_spec/score_spec.py tests/music_spec/test_meter_staged.py
git commit -m "feat(music): grouped and odd meters through plan, lead sheet and sidecar" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 22: Triplets: exact fractions in the staged rhythm, sidecar `timing`, ABC rounding

**Files:**
- Modify: `scripts/music_spec/staged.py` (`parse_rhythm` accepts `2/3`, `4/3`, `1/3` eighths; tuplet-group rule)
- Modify: `scripts/music_spec/compose.py` (lead-sheet durations as fractions; ABC gets durations rounded to the 32nd grid with each beat's sum kept exact; sidecar `"timing": [[onset_q, dur_q], …]` as fraction strings, only when the draft has tuplets)
- Modify: `scripts/music_spec/spec.py` (`load_draft` replaces note onsets/durations from `timing`; G0 check)
- Modify: `scripts/music_symbolic/midi_io.py` (onsets stay exact: ticks from `Fraction * TPB`)
- Modify: `tests/music_spec/test_meter_staged.py`

**Interfaces:**
- Produces: `parse_rhythm(text) -> list[tuple[str, Fraction]]` (eighths; floats in steps of 0.25 still accepted); `staged.tuplet_problems(row, metre) -> list[str]` (`"line N: a triplet group must start on a beat or a division and fill it exactly"`); G0 `"sidecar timing differs from the ABC by more than a 32nd at note K"` / `"… beat sum differs in bar B"`. `rhythm_feasible`/`min_pushes` unchanged (triplets are written, not searched).

- [ ] **Step 1: Failing tests** — `test_triplet_line_roundtrips_exactly` (staged artifacts with `2/3 2/3 2/3` → `assemble` → `compose.build` → `load_draft`: `Spec` keeps float onsets, so assert `abs(onset - k / 3) < 1e-9` (not `== Fraction(k, 3)`, which a float never equals; the exact values live in the sidecar `timing` as fraction strings) (F16); MIDI written and read back with mido: ticks 0, 160, 320, exact because `round(float * 480)`); `test_timing_survives_build_song` (F5); `test_triplet_must_fill_its_beat`; `test_timing_disagreement_named`; `test_old_rhythm_tokens_unchanged` (`parse_rhythm("3 1 ~2 _1")` equals today's values).
- [ ] **Step 2: Run** → FAIL; implement; run → PASS; guard `--diff` empty.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/staged.py scripts/music_spec/compose.py scripts/music_spec/spec.py scripts/music_symbolic/midi_io.py tests/music_spec/test_meter_staged.py
git commit -m "feat(music): triplets as exact fractions — staged rhythm, sidecar timing, MIDI" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 23: Pickups and longer lines (`Style.form`)

**Files:**
- Modify: `scripts/music_spec/styles.py` (`Form` dataclass: `pickups: bool = False`, `bars_per_line: tuple[int, int] = (1, 4)`; `Style.form`; extended in Task 30)
- Modify: `scripts/music_spec/staged.py` (`validate_plan` bars range from `st.form.bars_per_line`; rhythm `pickup: n` prefix; stress rules read the previous bar's weights; held-end rule on the previous line; first line's pickup → an intro bar of rests in `assemble`)
- Modify: `tests/music_spec/test_meter_staged.py`

**Interfaces:**
- Produces: a rhythm line `"pickup: 2 | 1 1 2 2 | …"` (the pickup's eighths sound in the previous line's last bar, which must then end with at least that much rest); `rhythm_slots` gives pickup slots negative onsets; message `"line N: pickups are not allowed in the X style"`; `"line N: the pickup needs N eighths of rest at the end of line N-1"`.

- [ ] **Step 1: Failing tests** — audit p2 `anacrusis_line_pickup` as literal artifacts: passes the stress rule under a test style with `form.pickups=True`; `assemble`+`compose`+`build_song`: the pickup syllable's onset is a quarter before the barline; same artifacts under common practice → the pickups message; `test_eight_bar_line_where_allowed`.
- [ ] **Step 2: Run** → FAIL; implement; run → PASS; guard `--diff` empty (common practice keeps `(1, 4)` and no pickups).
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/staged.py tests/music_spec/test_meter_staged.py
git commit -m "feat(music): pickups across lines and up to 8 bars per line where a style allows" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 24: Renderer for any meter; real time signatures in MIDI

**Files:**
- Modify: `scripts/music_symbolic/score.py` (`build_song` accepts every meter `Metre` supports; intro/outro bars keep each bar's meter)
- Modify: `scripts/music_symbolic/accomp.py` (nocturne left hand arpeggiates per beat group of `metre_at(bar)`; RH strong-beat rule reads `Metre.is_beat`; electro still raises for non-4/4)
- Modify: `scripts/music_symbolic/midi_io.py` (`write_score_midi(notes, pedal, bpm, path, bars=None)` and `write_vocal_midi(..., bars=None)` write a time-signature event at every bar whose meter changes; `bars=None` → 4/4 as today)
- Modify: `scripts/music_symbolic/build.py` (passes `song.spec.bars`; `score.json` gains `"meter": [[bar_start_q, "6/8", groups], …]`)
- Create: `tests/music_symbolic/test_meter_render.py`

**Interfaces:**
- Produces: `score.json["meter"]` (read by Task 25's guide); MIDI with real time signatures.

- [ ] **Step 1: Failing tests** — audit p2 `compose_build_meters` and `render_build_song` cases: a 3/4 and a 6/8 staged draft `build_song` without error; nocturne LH onsets in 6/8 fall on 0 and 1.5 per bar; `write_score_midi` of the 3/4 song read back with mido has one `time_signature` 3/4 at tick 0; a 4/4 v3 draft's MIDI bytes are unchanged vs before (`hashlib` of the file written by the old code path, captured as a literal in the test).
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_symbolic/test_meter_render.py -q` → FAIL; implement; run → PASS; `$PY -I -m pytest tests/music_symbolic -q` → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/score.py scripts/music_symbolic/accomp.py scripts/music_symbolic/midi_io.py scripts/music_symbolic/build.py tests/music_symbolic/test_meter_render.py
git commit -m "feat(music): render any supported meter; MIDI carries real time signatures" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 25: Meter through the guide, the caption and the ACE drivers

**Files:**
- Modify: `scripts/music_symbolic/guide.py` (bar length from `score.json["meter"]`; meta gains `"meter"` and `"ace_timesignature"`)
- Modify: `exp_output/final_v3/scripts/ace_common.py` (`caption(name, bpm, meter=None)`: appends the meter words when not 4/4)
- Modify: `exp_output/final_v3/scripts/run_ace.py`, `exp_output/ace_ru_cover/scripts/run_cover.py` (`timesignature` from the guide meta's `ace_timesignature`, `"4"` when absent). Older spike copies stay as they are (spec ruling).
- Create: `tests/ace_cover/test_meter_ace.py`

**Interfaces:**
- Consumes: `Metre.ace_timesignature`.
- Produces: guide meta `"meter": "6/8"`, `"ace_timesignature": "6"`; `guide.meta_for(score: dict, ...) -> dict` (the meta builder split out of `guide.main` so it is unit-testable without a render); `caption("x", 96, "6/8")` contains `"in 6/8"`. `run_cover.workflow(a, seed, tag)` takes an argparse-style object: its unit test passes a `types.SimpleNamespace` stub with the fields `workflow` reads.

- [ ] **Step 1: Failing tests** — guide meta of a 6/8 build (CPU: run `guide.main` on a small 6/8 build made in `tmp_path` with `--acc none`, or unit-test the meta builder split out as `guide.meta_for(score: dict, ...) -> dict`) has `"6"`; the cover workflow built by `run_cover` from that meta carries `"timesignature": "6"` (unit-test its workflow builder); old meta without the field → `"4"`; `test_existing_captions_unchanged` still passes; `caption(n, bpm, "4/4") == caption(n, bpm)`.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/ace_cover -q` → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/guide.py exp_output/final_v3/scripts/ace_common.py exp_output/final_v3/scripts/run_ace.py exp_output/ace_ru_cover/scripts/run_cover.py tests/ace_cover/test_meter_ace.py
git commit -m "feat(music): real meter in guide meta, ACE time-signature field and caption words" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 26: Meter properties, glossary rows and round trip

**Files:**
- Modify: `tests/music_spec/test_theory_properties.py` (group starts partition the bar; `weight` never inverts `beatStrength` on the sixteenth and twelfth grids for every meter, and is strictly rank-equivalent on sixteenths for the meters Task 18's `STRICT` lists (see *Rank equivalence with music21*); syncopation size = weight(stronger crossed) − weight(onset) > 0 exactly when held across it)
- Modify: `docs/research/2026-12-20-composing-process-handbook.md` (*Theory as algebra*: Metre, syncopation, push rows)
- Modify: `scripts/music_spec/to_musicxml.py` (`check_roundtrip` compares meter with groups per bar)
- Modify: `tests/music_spec/test_roundtrip.py` (created in Task 16; F25)

- [ ] **Step 1: Write the property tests and the round-trip test** (`5/4` 3+2 and 6/8 drafts round-trip with no problems).
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_theory_properties.py tests/music_spec/test_roundtrip.py -q` → PASS after implementing the round-trip meter check (a property failure is a `meter` bug, fixed there).
- [ ] **Step 3: Commit**

```bash
git add tests/music_spec/test_theory_properties.py tests/music_spec/test_roundtrip.py scripts/music_spec/to_musicxml.py docs/research/2026-12-20-composing-process-handbook.md
git commit -m "test(music): meter and syncopation properties; MusicXML round trip checks meter groups" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 27: Meter score-change report and slice gate

**Files:** `$SCORE_CHANGES` (*Meter and rhythm slice*), `exp_output/composer_fundamentals_build/progress.md`

- [ ] **Step 1: Report** — `$PY -m scripts.music_spec.style_regression --table --against <meter slice-start rev>` and `--diff --against <same>` into the section; one justification line per change. Expected: no change at all (old meters reproduce exactly); only Task 20's syncopation entries if any.
- [ ] **Step 2: Gate** — `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` → all pass; record count/time; fresh slice reviewer with the review brief.
- [ ] **Step 3: Commit**

```bash
git add docs/research/*-composer-fundamentals-score-changes.md exp_output/composer_fundamentals_build/progress.md
git commit -m "docs(music): meter slice score-change report — before/after verdicts of the guard set" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

# Style as data, form and briefs slice

### Task 28: `Style` schema as data; common practice and electro-swing re-expressed; profiles checked at import

**Files:**
- Modify: `scripts/music_spec/styles.py`
- Modify: `scripts/music_spec/harmony.py` (`tendencies`/`note_role` read `style.voice_leading` and `style.chord_scales`; the applied rule reads `style.deceptive` directly instead of through `getattr`) (F11)
- Modify: `scripts/music_spec/staged.py`, `scripts/music_spec/staged_run.py`, `scripts/music_symbolic/accomp.py` (callers of the moved fields)
- Create: `tests/music_spec/test_style_data.py`

**Interfaces:**
- Produces (spec *Style as data* table; every default reproduces today; `dominant_needs_seventh` from Task 13 stays a top-level field):
  - `modes: frozenset = frozenset({"major", "minor"})` (a `{...}` set literal default raises `ValueError` at class creation, pre-flight probe q6 (F15); same for every set/dict default below)
  - `chord_menu: tuple[MenuEntry, ...] = ()` (Task 5): **overrides only** — an entry decides a matching chord's reading; it never limits which chords a style may use. Common practice keeps `()`; the corpus test (Task 14) runs on it.
  - `allowed_kinds: frozenset = frozenset(harmony.KINDS)` (new, F7): the allow-list, by reading kind. Default everything, so common practice and electro (which keep the default) read exactly as today; Task 29's validator names a chord whose kind is not in it; Task 31 narrows it for blues, jazz_standard and modal_soul_jazz. `check_profile` requires every `chord_menu` entry's kind to be in `allowed_kinds`.
  - `deceptive: bool = True` (F8; read by Task 6's applied rule; `False` for blues in Task 31)
  - `cadences`, `final`, `closing`, `open_` (Task 8), `open_line_required: bool = True`
  - `syncopation: SyncopationRules` (Task 20)
  - `@dataclass(frozen=True) class HarmonicRhythm: per_bar: tuple[int, int] = (1, 2); on_beats_only: bool = True; band: tuple[float, float] = (0.5, 2.0)`; `Style.harmonic_rhythm`
  - `form: Form` (Task 23; Task 30 adds templates)
  - `@dataclass(frozen=True) class VoiceLeading: leading_tone_rises: bool = True; sevenths_fall: bool = True; parallels: str = "report"; nonchord_types: frozenset = all types but "unprepared"; six_four_check: bool = True`; `Style.voice_leading` (replaces `leading_tone_rises`, `seventh_falls`)
  - `extensions`, `blue_notes` as today; `chord_scales: bool = False`
  - `texture: str = "nocturne"`, `feel: str = "straight"` (electro: `"electro_swing"`, `"straight"`); `accomp.STYLE_TEXTURE` is replaced by `Style.texture`
  - `meters`, `meter_groups` (Task 21; `meter_groups` defaults through `field(default_factory=dict)`)
  - `KNOWN_MODES`, `KNOWN_TEXTURES = ("nocturne", "electro_swing", "blues_shuffle", "jazz_swing", "soul_jazz_riff")`, `KNOWN_FEELS = ("straight", "swing", "shuffle")`; `check_profile(st: Style) -> list[str]` and a module-level loop that raises `ValueError` at import for any profile naming an unknown mode, cadence key, template, texture or feel, a chord-menu kind outside `allowed_kinds`, or a `meter_groups` grouping `Metre` does not accept.
- `ELECTRO_BRIEF_BEFORE` (Task 8) must still equal `style_limits(ELECTRO_SWING)` after the move.

- [ ] **Step 1: Failing tests** — `test_every_profile_loads` (`check_profile(s) == []` for all `STYLES`); `test_unknown_texture_fails_at_check` (`check_profile(replace(CP, texture="polka"))` names it); `test_defaults_are_todays_behaviour` (CP's `harmonic_rhythm == HarmonicRhythm()`, `voice_leading.parallels == "report"`, `form.bars_per_line == (1, 4)`, `texture == "nocturne"`).
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_style_data.py -q` → FAIL; implement; move callers of the old fields (`staged`, `staged_run`, `accomp.texture_for`, `harmony`); check `rg -n "\bseventh_falls\b|\b(style|st|ES|CP)\.leading_tone_rises\b" scripts` prints nothing (F11: the old top-level fields are gone, `seventh_falls` is renamed `sevenths_fall`); run `tests/music_spec tests/music_symbolic` → PASS; guard `--diff` empty (re-expression is identical, spec acceptance *style_regression identical*).
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/harmony.py scripts/music_spec/staged.py scripts/music_spec/staged_run.py scripts/music_symbolic/accomp.py tests/music_spec/test_style_data.py tests/music_spec/
git commit -m "refactor(music): Style as data — harmonic rhythm, voice leading, texture, feel; profiles checked at import" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 29: Validators read the new style fields

**Files:**
- Modify: `scripts/music_spec/staged.py` (`validate_plan`: `key` mode in `st.modes`; `validate_harmony`: chords per bar and on-beat changes from `st.harmonic_rhythm`, a chord whose reading's kind is outside `st.allowed_kinds` named (`"line N: Db7 (subV7, tritone_sub) is not among the X style's chord kinds"`; F7: the allow-list is `allowed_kinds`, never `chord_menu`, so electro's three menu entries do not turn every other electro chord into a violation), open line only when `st.open_line_required`; `validate_surface`: `st.voice_leading` (parallels `"forbid"` → violation `"line N: parallel fifths/octaves between melody and bass at chord K"`), non-chord types from `st.voice_leading.nonchord_types`, a chord-scale tension on a strong position counts as stable when `st.chord_scales`)
- Modify: `scripts/music_spec/score_spec.py` (harmonic-rhythm band from the style; strong-position tension stable when `chord_scales`)
- Create: `tests/music_spec/test_style_rules.py`

- Also: the score's `syncopation` band and a new reported `sixteenth_density` number read `st.syncopation.band` / `.sixteenth_density` (band score, not a gate; `None` = not reported, so common practice and electro numbers do not change).

- [ ] **Step 1: Failing tests** — a test style per field: `modes={"dorian"}` plan with `F dorian` passes and `Eb` fails; `harmonic_rhythm.per_bar=(1, 4)` allows four chords; a style whose `allowed_kinds` lacks `tritone_sub` names `Db7` with its figure and kind; electro (default `allowed_kinds`) names nothing new; `open_line_required=False` drops the open-line violation; `parallels="forbid"` flags a parallel-fifths surface; common practice: all existing messages unchanged.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_style_rules.py -q` → FAIL; implement; run → PASS; guard `--diff` empty.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/staged.py scripts/music_spec/score_spec.py tests/music_spec/test_style_rules.py
git commit -m "feat(music): validators read modes, chord menu, harmonic rhythm, voice leading and chord scales from the style" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 30: Form templates, phrase types, hypermeter

**Files:**
- Modify: `scripts/music_spec/styles.py` (`Form` gains `templates: frozenset = frozenset({"free"})`, `phrase_types: frozenset = frozenset({"period"})`, `hypermeter: int | None = None`; `TEMPLATES` data; set and dict literals as dataclass defaults raise at class creation (F15))
- Modify: `scripts/music_spec/staged.py` (`validate_plan` reads `plan.template`, `plan.lines[i].phrase`; `validate_harmony` checks template degrees and lifts "chords must match" for a template's repeat-over-new-chords pair; hypermeter check)
- Create: `tests/music_spec/test_form.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Template: name: str; lines: tuple[int, ...]` (bars per line) `; groups: tuple[str, ...]; degrees: tuple[tuple[str, ...], ...] | None` (Roman figures per bar, variants as alternatives: `("IV7", "I7")` for quick-IV) `; same_melody_new_chords: tuple[tuple[int, int], ...] = (); section_keys: dict[int, str] = field(default_factory=dict)` (allowed key changes, relative: `{2: "IV"}`).
  - `TEMPLATES = {"free": …, "twelve_bar_aab": Template(lines=(4, 4, 4), groups=("A", "A", "B"), degrees=12 bars I7 IV7 I7 I7 | IV7 IV7 I7 I7 | V7 IV7 I7 I7 with quick-IV in bar 2 and V7 in bar 12 as variants, same_melody_new_chords=((0, 1),)), "aaba_32": Template(lines=(8, 8, 8, 8), groups=("A", "A", "B", "A"), section_keys={2: "any"}), "vamp_16_aabb": Template(lines=(4, 4, 4, 4), groups=("A", "A", "B", "B"))}`.
  - Phrase type `sentence` (1 + 1 + 2 bars: a a' b) checked on the declared lines; `period` as today.
  - Hypermeter: with `form.hypermeter = n`, a cadence arrival must sit in the last bar of an n-bar group: violation in a templated style, a reported score (`hypermeter_fit`, held out) elsewhere.
- Error: unknown template → `"template must be one of … in the X style"`.

- [ ] **Step 1: Failing tests** — audit p3 `blues_aab_plan`, `blues_aab_harmony_A_Aprime`, `blues_aab_group_rule` with a test style allowing `twelve_bar_aab`: lines 1–2 share melody A over I7 and IV7 bars and pass; the same artifacts with `template: "free"` fail with today's "chords must match" message; a sentence-declared line pair checks; a cadence arriving in bar 3 of a 4-bar group is flagged under hypermeter 4.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_form.py -q` → FAIL; implement; run → PASS; guard `--diff` empty.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/staged.py tests/music_spec/test_form.py
git commit -m "feat(music): form templates (12-bar AAB, AABA 32, 16-bar vamp), sentence phrases, hypermeter" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 31: The three new profiles: `blues`, `jazz_standard`, `modal_soul_jazz`

**Files:**
- Modify: `scripts/music_spec/styles.py` (`BLUES`, `JAZZ_STANDARD`, `MODAL_SOUL_JAZZ` in `STYLES`; `Cadence.pre_approach`)
- Modify: `scripts/music_spec/harmony.py` (`Cadence.matches` and `Progression.cadence_at` read `pre_approach`, two readings back) (F10: the commit already staged it; now listed)
- Create: `tests/music_spec/test_new_styles.py`

**Interfaces:**
- Produces (spec *New profiles*; data only):
  - `blues`: modes major; blue notes b3 b5 b7 (`(3, 6, 10)`); menu `I7`, `IV7`, `V7` as `diatonic` with functions T, S, D; their sevenths are stable through `voice_leading=VoiceLeading(sevenths_fall=False, leading_tone_rises=False)` (F10: the field that carries "stable"); `allowed_kinds=frozenset({"diatonic"})` (F7: a chord outside I7–IV7–V7 that reads chromatic, applied or borrowed is named); `deceptive=False` (F8); `twelve_bar_aab`; cadences: tonic `I7` arrival from `V7` or `IV7`; `open_line_required=False`; pushes an eighth (`push_offsets=(1.0,)`), `max_push_share` 0.3; `feel="shuffle"`; `texture="blues_shuffle"`; meters `4/4`, `12/8`.
  - `jazz_standard`: modes major, minor; `allowed_kinds` = every kind but `modal` (F7); menu entries only where a figure needs an explanation in the brief (applied figures in it are permission only, spec *Order of reading*): applied chains, `subV7/x`, backdoor, mediants, mixture, Neapolitan, aug6; cadences ii–V–I in major and minor (`approach` = D with a preceding S checked by `cadence_at` reading two back: `Cadence.pre_approach: dict | None = None` added); `aaba_32` with bridge key change; `chord_scales=True`; pushes `(1.0, 0.5)`; `feel="swing"`; `texture="jazz_swing"`.
  - `modal_soul_jazz`: modes dorian (minor-pentatonic melody allowed: blue/extension set covers it); menu `i7` (T), `bVI7`, `VI7`, `bII7`-type half-step moves and mediants as `colour`; `allowed_kinds = {"modal", "mediant"}` plus the kinds its menu entries name (F7), so a chord salad still fails; modal cadences `IV7 → i`, `bVII → i`, `bVI7 → i`, `i` held; `vamp_16_aabb`; `open_line_required=False`; even eighths with sixteenth anticipations over the barline (`push_offsets=(0.5,)`), `sixteenth_density=(0.1, 0.4)`; `harmonic_rhythm.per_bar=(0, 2)` (held chords across bars: a bar with no new chord); `feel="straight"`; `texture="soul_jazz_riff"`.
  - Each profile's `handbook` names its new section (Task 32).

- [ ] **Step 1: Failing tests** (literal artifacts, audit p3)

```python
def test_blues_aab_stanza_passes():           assert all_stages(BLUES_AAB, "blues") == {}
def test_blues_stanza_fails_common_practice(): assert "chords must match" in " ".join(all_stages(BLUES_AAB, "common_practice")["harmony"])
def test_blues_g3_passes(tmp_path):            assert gates(blues_draft(tmp_path))["G3_key"] is None    # was 75 %
def test_dorian_vamp_passes():                 assert all_stages(DORIAN_VAMP_16, "modal_soul_jazz") == {}   # no PAC needed
def test_dorian_target_shape_reads_as_colour():   # backlog shape: i7, a dominant a major third down, a m7 a half step up, i7
    rs = analyse(["Fm7", "Db7", "Dm7", "Fm7"], parse_key("F dorian"), MODAL_SOUL_JAZZ).readings
    assert [r.function for r in rs] == ["T", "colour", "colour", "T"] and all(r.kind != "chromatic" for r in rs)
def test_chord_salad_still_fails():            assert all_stages(CHORD_SALAD, "modal_soul_jazz")["harmony"]
def test_aaba_bridge_in_iv_passes():           assert all_stages(AABA_BRIDGE_DECLARED, "jazz_standard") == {}
def test_undeclared_bridge_fails_with_applied_message():
    assert any("should go to" in v for v in all_stages(AABA_BRIDGE_UNDECLARED, "jazz_standard")["harmony"])
def test_jazz_applied_menu_is_permission_only():
    assert any("D7 is V7/V" in v for v in all_stages(JAZZ_UNRESOLVED_D7, "jazz_standard")["harmony"])
def test_blues_sevenths_stable():              # F10: I7's seventh (Bb) has no falling duty in blues
    t = analyse(["C7", "F7"], parse_key("C"), BLUES).tendencies(0)
    assert not any(x.pc == 10 and x.direction == -1 for x in t)
def test_blues_names_a_chord_outside_its_kinds():   # F7: allowed_kinds, not chord_menu
    assert any("not among the blues style's chord kinds" in v for v in all_stages(BLUES_WITH_A7_DM, "blues")["harmony"])
```

`all_stages(artifacts, style) -> dict[str, list[str]]` (non-empty stages only) is a test helper over `staged.VALIDATORS`. Lyrics for these fixtures: short synthetic lines written into `tmp_path` (no names).

- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_new_styles.py -q` → FAIL; implement the profiles (+ `Cadence.pre_approach`); run → PASS; guard `--diff` empty (new profiles touch no existing set).
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/styles.py scripts/music_spec/harmony.py tests/music_spec/test_new_styles.py
git commit -m "feat(music): blues, jazz_standard and modal_soul_jazz profiles as style data" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 32: Handbook style sections and the brief that prints the menu

**Files:**
- Modify: `docs/research/2026-12-20-composing-process-handbook.md` (sections *Blues*, *Jazz standard*, *Modal soul-jazz*: how their chords are built and resolve, form, rhythm devices; written from the saved sources in `docs/research/sources/2026-12-21-jazz-style/` and the comparison. Any new fetch runs `scripts/research/save_source.py` against non-owner hosts and so **waits for Kirill's explicit yes** (F24), asked once by the controller with the list of URLs; nothing fetches those pages another way (no curl, web-fetch agent or browser in its place). Without a yes, the sections are written from the already saved sources only and any gap is listed in the commit body)
- Modify: `scripts/music_spec/staged_run.py` (`style_limits` prints the chord menu as Roman figures with one-line explanations, cadence patterns, rhythm devices (pushes, named patterns, triplets, pickups), the form template and the modes; `SONGS` gains a one-line song idea per new style, about Umka only)
- Create: `tests/music_spec/test_briefs.py`
- Modify: `docs/CHANGELOG.md`

- [ ] **Step 1: Failing tests** — for each new style the brief contains every menu figure (`"V7/x"`, `"subV7"`, `"bVI7"` …), every cadence name, the template name, the mode names, `"pickup"` when allowed; `style_limits(COMMON_PRACTICE) == ""` and `test_electro_brief.py` (the literal captured in Task 8) still passes; `handbook_sections(stage, st)` finds every section a profile names.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_spec/test_briefs.py -q` → FAIL; implement and write the sections; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_spec/staged_run.py tests/music_spec/test_briefs.py docs/research/2026-12-20-composing-process-handbook.md docs/CHANGELOG.md docs/research/sources/2026-12-21-jazz-style/   # the sources path only if a confirmed fetch added files
git commit -m "feat(music): briefs print each style's chord menu, cadences, rhythm devices and form; handbook style sections" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 33: Tension curve (held out, partitura optional)

**Deferred — do not execute in this build (pre-flight ruling F19).** `partitura` is not installed in `.venv-music` and nothing installs it, so the score would never run in the suite: `test_tension_rises_to_climax` would always skip, and `test_tension_skips_without_partitura` would assert the opposite behaviour the day partitura is installed. The spec (its *Tension curve* paragraph, and *Deferred*: "tension curves as a constraint") calls it optional, held out and "not a constraint", skipped when partitura is absent; nothing consumes it and no acceptance song needs it. The controller marks Task 33 *deferred* in `progress.md` and moves to Task 34; the slice gate does not wait for it.

To revive it later (a separate decision with Kirill): pin `partitura` in `.venv-music` (`uv pip install --python /home/newub/w/vamp-interface/.venv-music/bin/python partitura==<version>`, recorded in `docs/archive-locations.md` and checked by a `test_theory_env.py` assertion like music21's), then implement `score_spec.tension_scores(spec) -> {"tension_climax": float}` in `HELD_OUT` (partitura's spiral-array tension per bar; score = share of bars whose tension rises to the climax line and falls after) with a test that runs, not skips, and no skip-inverse test.

### Task 34: Style slice score-change report and slice gate

- [ ] **Step 1: Report** — `--table` and `--diff --against <style slice-start rev>` into *Style slice* of `$SCORE_CHANGES`; expected: identical for common practice and electro (spec acceptance), so any change is a bug to fix before the gate. Note Task 33 as deferred (F19).
- [ ] **Step 2: Gate** — `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` → all pass; fresh slice reviewer with the review brief.
- [ ] **Step 3: Commit**

```bash
git add docs/research/*-composer-fundamentals-score-changes.md exp_output/composer_fundamentals_build/progress.md
git commit -m "docs(music): style slice score-change report — before/after verdicts of the guard set" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

# Performance layer slice

Ruling carried: `nocturne` and `electro_swing` are not ported; they render exactly as today. The engine serves `blues_shuffle`, `jazz_swing`, `soul_jazz_riff`. Ideas only from MMA, Impro-Visor and Band-in-a-Box (GPL/commercial): no code copied.

### Task 35: `feel.py`: swing, shuffle, laid-back

**Files:**
- Create: `scripts/music_symbolic/feel.py`
- Create: `tests/music_symbolic/test_feel.py`
- Modify: `tests/music_spec/test_theory_properties.py` (swing-map property)

**Interfaces:**
- Produces (spec *Interface*): `@dataclass(frozen=True) class Feel: kind: str; ratio: float | None = None; laid_back_ms: float = 0.0`; `swing_ratio_for(bpm: float) -> float` (about 2.0 at 100 bpm and slower, falling linearly to 1.2 at 240 bpm, clamped; the jazz-style report's numbers in `docs/research/sources/2026-12-21-jazz-style/report.md` override these if they differ — cite the line); `apply(feel: Feel, onset_q: Fraction, metre: Metre) -> float` (bar-relative quarters in and out: piecewise-linear inside each beat of the metre, fixing the beat boundaries and sending the half-beat to r/(1+r); straight = identity; shuffle = swing with ratio 2.0 in 4/4, identity in 12/8 where the triplet feel is written); `feel_for(style) -> Feel`; `apply_events(feel, events: list[tuple[float, float]], bars, bpm) -> list[tuple[float, float]]` (onset and end mapped, laid-back offset added in quarters from `laid_back_ms` and `bpm`).

- [ ] **Step 1: Failing tests** — `apply(Feel("swing", 2.0), F(1, 2), Metre("4/4")) == pytest.approx(2/3)`; monotone on a 1/48 grid; beat boundaries fixed (`apply(.., 1) == 1`, downbeat 0 never moves); a push at `F(7, 2)` held over beat 4 stays before beat 4 after swing; property in `test_theory_properties.py`: for r in (1, 1.5, 2, 3) the map fixes 0 and 1 and sends ½ to r/(1+r).
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_symbolic/test_feel.py tests/music_spec/test_theory_properties.py -q` → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/feel.py tests/music_symbolic/test_feel.py tests/music_spec/test_theory_properties.py
git commit -m "feat(music): feel — monotone swing/shuffle timing map and laid-back offset" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 36: `patterns.py` engine and the walking bass

**Files:**
- Create: `scripts/music_symbolic/patterns.py`
- Create: `tests/music_symbolic/test_patterns.py`

**Interfaces:**
- Consumes: `accomp.PNote`, `accomp.chord_spans`, `harmony.analyse` readings (via `song.spec.key_at` and the style), `Spec.metre_at`, `meter.hyper_weight`.
- Produces:
  - `@dataclass(frozen=True) class DrumHit: onset_q: float; kind: str; vel: int = 100` (iterable as `(onset_q, kind, vel)`).
  - `@dataclass(frozen=True) class Ctx: reading: ChordReading; next_reading: ChordReading | None; metre: Metre; bar_index: int; hyper: float; lo: int; hi: int; start_q: float; end_q: float` — the one argument every pattern function takes.
  - `TEXTURES: dict[str, dict[str, Callable[[Ctx], list[PNote | DrumHit]]]]` (part name → pattern), filled across Tasks 36–39; `render(song, texture: str) -> tuple[list[PNote], list[DrumHit]]`; `check_rules(song, notes, hits, texture) -> dict`; `rules_broken(rules: dict) -> list[str]`.
  - `walking_bass(ctx) -> list[PNote]`: quarters; beat 1 the reading's bass; beats 2–3 chord tones or chord-scale steps; beat 4 a chromatic or diatonic approach (≤ 2 semitones) to the next chord's bass; range E1–C3 (28–48).
  - Rules: `bass_on_beat1_share >= 0.90`, `beat4_approach_share >= 0.80`, `bass_out_of_range == 0`.
  - A texture asked for a meter it does not support raises `ValueError` naming both (`jazz_swing` supports 4/4).

- [ ] **Step 1: Failing tests** — on a 12-bar blues in F, a ii–V–I chain (`Dm7 G7 | Cmaj7 | Em7 A7 | Dm7 G7`) and a Dorian vamp (all built as `Song`s from small lead sheets in `tmp_path`, CPU only): walking-bass rules pass; every note in 28–48; `render(song_6_8, "jazz_swing")` raises naming `6/8` and `jazz_swing`.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_symbolic/test_patterns.py -q` → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/patterns.py tests/music_symbolic/test_patterns.py
git commit -m "feat(music): pattern engine over chord readings and metres; walking bass with its rules" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 37: Boogie/shuffle bass and riff/ostinato parts (with the `riff:` lead-sheet line)

**Files:**
- Modify: `scripts/music_symbolic/patterns.py` (`boogie_bass`, `riff_part`)
- Modify: `scripts/music_spec/compose.py`, `scripts/music_spec/spec.py` (optional `riff:` head line → sidecar `"riff": "1 b3 4 5 | b7 5 4 b3"`; `Spec.riff: str | None`)
- Modify: `scripts/music_spec/styles.py` (`Style.default_riff: str | None = None`, added to the Task 28 schema so `check_profile` accepts it and checks it parses with `parse_riff`; `modal_soul_jazz` gets our own default figure)
- Modify: `tests/music_symbolic/test_patterns.py`

**Interfaces:**
- Produces: `boogie_bass(ctx)`: root–5–6–b7 figure per chord in swung eighths (swing applied later by `feel`); `riff_part(ctx, figure: str, register: tuple[int, int])`: a one- or two-bar figure in chord-relative degrees, translated onto each chord's root (transposition = translation); `parse_riff(text) -> list[list[tuple[int, int]]]` (degree, alteration per eighth slot; `-` = rest). Rules: `riff_translation_exact` (every bar's figure equals the default/override shifted by the chord root), `boogie_pattern_share == 1.0`.

- [ ] **Step 1: Failing tests** — blues: every bar's boogie notes are {root, 5, 6, b7} of its chord; Dorian vamp with the default riff: bar k's riff = bar 0's riff + (root_k − root_0); a lead sheet with `riff:` overrides the default and round-trips through the sidecar; `build_song(...).spec.riff` equals the loaded draft's (F5: `_shift_spec` carries it through `dataclasses.replace`).
- [ ] **Step 2: Run** → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/patterns.py scripts/music_spec/compose.py scripts/music_spec/spec.py scripts/music_spec/styles.py tests/music_symbolic/test_patterns.py
git commit -m "feat(music): boogie bass and riff/ostinato parts; optional riff line in the lead sheet" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 38: Comping with rootless voicings that sound every written tension

**Files:**
- Modify: `scripts/music_symbolic/patterns.py` (`comp`, `rootless_voicing`)
- Modify: `tests/music_symbolic/test_patterns.py`

**Interfaces:**
- Produces: `rootless_voicing(reading, key, style, lo=48, hi=72, prev: list[int] | None = None) -> list[int]` (third, seventh, and the written tensions, then available tensions from `chord_scale`; nearest to `prev`); `comp(ctx, rhythm: str = "charleston")` (beat 1 and the and of 2; `"anticipate"` = the and of 4 tied over into the next chord, used on the bar before a chord change at `hyper` < 1). Never a pitch class the melody sounds an octave or less above it (`accomp.clashes`). Rules: `written_tensions_sounded == 1.0`, `comp_clashes == 0`, register C3–C5.

- [ ] **Step 1: Failing tests** — `G7b9` voicing contains Ab (68 mod 12 = 8) and `F7#11` contains B (11); every written tension in the ii–V–I fixture sounds; no comp note clashes with the fixture's melody.
- [ ] **Step 2: Run** → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/patterns.py tests/music_symbolic/test_patterns.py
git commit -m "feat(music): rootless comping voicings that sound every written tension" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 39: Drum kits and synthetic snare, hat and ride voices

**Files:**
- Modify: `scripts/music_symbolic/patterns.py` (`kit_backbeat`, `kit_shuffle`, `kit_jazz_ride`, `kit_soul_jazz`)
- Modify: `scripts/music_symbolic/drums.py` (`snare`, `hat`, `ride` voices; `render` accepts `(q, kind)` and `(q, kind, vel)` items, velocity scaling amplitude by `vel / 100`)
- Modify: `tests/music_symbolic/test_patterns.py`, `tests/music_symbolic/test_electro_texture.py` (unchanged assertions must still pass)

**Interfaces:**
- Produces: kits per spec *Patterns* (backbeat: kick 1 and 3, snare 2 and 4, eighth hats; shuffle: swung hats, snare 2 and 4; jazz ride: spang-a-lang (ride on 1, 2, and-of-2, 3, 4, and-of-4) with hat on 2 and 4; soul-jazz: straight eighths with ghost snares at vel 30); accents as velocities only (backbeat snare 110, ghost 30, comp accents 100 vs 80). Rules: `snare_on_2_4_share == 1.0` where the kit has a backbeat, `ride_pattern_share >= 0.95` for jazz ride.

- [ ] **Step 1: Failing tests** — kit positions per bar for each kit on a 4/4 bar; `drums.render` of an electro hit list is byte-identical to before (hash literal); `drums.render([(0.0, "snare", 30)], …)` peak is about 0.3 × `[(0.0, "snare", 100)]`.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_symbolic -q` → FAIL; implement; run → PASS.
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/patterns.py scripts/music_symbolic/drums.py tests/music_symbolic/test_patterns.py tests/music_symbolic/test_electro_texture.py   # the last only if it was edited
git commit -m "feat(music): backbeat, shuffle, jazz-ride and soul-jazz kits; synthetic snare, hat and ride" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 40: Wire the engine into the build and the guide; render smoke test

**Files:**
- Modify: `scripts/music_symbolic/patterns.py` (`TEXTURES["blues_shuffle"] = {bass: boogie_bass, keys: comp, drums: kit_shuffle}`, `"jazz_swing" = {walking_bass, comp, kit_jazz_ride}`, `"soul_jazz_riff" = {riff bass, riff piano, comp anticipations, kit_soul_jazz}`)
- Modify: `scripts/music_symbolic/build.py` (`stage_score`: textures in `patterns.TEXTURES` go through `patterns.render` + `patterns.check_rules`, then the feel is applied to the vocal, every part and the hits through two small adapters added to `feel.py` (F27): `apply_notes(feel, notes, bars, bpm) -> list` maps each `PNote`/vocal note's `onset` and `onset + dur` through `apply_events` and keeps pitch and velocity; `apply_hits(feel, hits, bars, bpm) -> list[DrumHit]` maps `onset_q` and keeps `kind` and `vel`; `score.json` records `feel`, and `score.json["drums"]` items gain `"vel"` for the new textures (`{"onset_q", "kind", "vel"}`); the nocturne and electro paths are untouched: they never call the adapters, and electro keeps its two-field drum items)
- Modify: `scripts/music_symbolic/feel.py` (`apply_notes`, `apply_hits`) (F27)
- Modify: `scripts/music_symbolic/guide.py` (`--acc texture`: the build's rendered parts plus `drums.render` of `score.json["drums"]`, passing `vel` when the item has it)
- Modify: `pyproject.toml` (F18: under the existing `[tool.pytest.ini_options]`, add `"render_smoke: renders audio through sfizz; run once per slice gate with -m render_smoke"` to `markers` and `addopts = "-m 'not render_smoke'"`. Never a new `pytest.ini` or a marker block in `conftest.py`: a `pytest.ini` would take precedence over `pyproject.toml` and silently drop `pythonpath = ["src"]` and the `slow` marker. Measured in pre-flight probe q7: with that `addopts`, a plain run deselects the marked test and a command-line `-m render_smoke` overrides it and runs only the marked one)
- Create: `tests/music_symbolic/test_texture_build.py` (CPU), and a marked smoke test `@pytest.mark.render_smoke` (one bar per texture through `sfizz`; deselected by default by the `pyproject.toml` `addopts` above, run once per slice gate with `-m render_smoke`)

- [ ] **Step 1: Failing tests** — a blues build's `score.json` has `texture == "blues_shuffle"`, `feel == "shuffle"`, swung eighths in the written MIDI (onset of the off-beat eighth at 2/3 of a beat at 80 bpm); the downbeat never moves; a pushed syllable stays before its beat; a v3 draft's build `score.json`, parsed, equals the committed build log's parsed JSON once the keys this plan adds are removed from the new one (`meter` from Task 24, `roundtrip_readings` from Task 16, `feel` from this task) (F21: a byte comparison cannot pass once those keys exist); an electro build's `score.json["drums"]` items still have exactly the keys `onset_q` and `kind`.
- [ ] **Step 2: Run** `$PY -I -m pytest tests/music_symbolic -q` → FAIL; implement; run → PASS. Then `$PY -I -m pytest tests/music_symbolic -m render_smoke -q` once (CPU sfizz; record time in progress).
- [ ] **Step 3: Commit**

```bash
git add scripts/music_symbolic/patterns.py scripts/music_symbolic/build.py scripts/music_symbolic/feel.py scripts/music_symbolic/guide.py pyproject.toml tests/music_symbolic/
git commit -m "feat(music): build and guide render the new textures with their feel; render smoke test" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

### Task 41: Performance slice score-change report and slice gate

- [ ] **Step 1: Report** — `--table` and `--diff --against <performance slice-start rev>` into *Performance slice*; expected: no verdict or score change (the layer is render-only). Add the render-smoke result.
- [ ] **Step 2: Gate** — `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` → all pass, plus the marked smoke run once; fresh slice reviewer with the review brief.
- [ ] **Step 3: Commit**

```bash
git add docs/research/*-composer-fundamentals-score-changes.md exp_output/composer_fundamentals_build/progress.md
git commit -m "docs(music): performance slice score-change report — before/after verdicts of the guard set" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
```

# Acceptance songs (stops before GPU work)

Order: blues, jazz_standard, modal soul-jazz Umka. All Russian first (spec ruling). Songs about Umka only, no other named people; no artist name in filenames, captions or tags. Stages by Kimi through `staged_run` (office key, `kimi-for-coding/k3.1-pro`, house spend order). Archive per song under `exp_output/fundamentals_acceptance/<song>/` with `progress.md` and `report.md`; no audio in git.

### Task 42: Manual verification guide

**Files:** Create `docs/guides/composer-fundamentals-manual-check.md` (new `docs/guides/` folder)

- [ ] **Step 1: Write** a copy-paste guide for a non-developer: happy paths (analyse a progression and read its figures; build a 3/4 and a 6/8 draft and open the MIDI; compose the blues fixture and read its brief), edge cases (unconfirmed D7 message, Dorian key in the lead sheet, a triplet line, a pickup, a 5/4 plan rejected in common practice), round trips (lead → ABC + sidecar → MusicXML → re-import; transposed build keeps the mode). Each step: command, what to look at, what "right" looks like.
- [ ] **Step 2: Commit** `docs(music): manual verification guide for the composer fundamentals`.

### Task 43: Blues lyrics (Russian)

- [ ] **Step 1:** Write `data/song_spec/lyrics/umka_blues.ru.txt` with the staged run's lyric stage (Kimi): three 12-bar AAB stanzas (line 1 repeated as line 2, line 3 answers), about Umka only, stresses marked so `lyrics.dictionary_problems` is empty.
- [ ] **Step 2:** Check: `$PY -I -c "from scripts.music_spec.lyrics import load_lyrics, dictionary_problems; print(dictionary_problems(load_lyrics('data/song_spec/lyrics/umka_blues.ru.txt')))"` → `[]`; `staged.facts(...)` loads; AAB line pairs share stress patterns.
- [ ] **Step 3:** Commit the lyric file (`feat(music): blues acceptance lyrics (RU) for review`).
- [ ] **Step 4: Kirill reviews lyrics.** Stop here until he approves or edits them.

### Task 44: Blues compose, check and symbolic render (CPU)

- [ ] **Step 1:** `staged_run` with `--style blues`, the approved lyrics, up to 3 attempts; every stage passes; `assemble` + `compose.build` → `data/song_spec/drafts/fundamentals/blues_ru_a1.{abc,lyrics.json,lead}`.
- [ ] **Step 2:** `score_spec` gates all pass; `phrase_check` findings recorded. Snapshot (F13): `DRAFT_ROOTS` already contains all of `data/song_spec/drafts`, and `snapshot()` walks every tracked `.abc` under it, so committing the new draft adds a `drafts` entry and the strict `test_snapshot_identical[drafts]` fails in that same commit. Therefore, before committing: `git add` the draft (so `git ls-files` sees it), run `$PY -m scripts.music_spec.style_regression --diff` and confirm the only lines are `drafts data/song_spec/drafts/fundamentals/blues_ru_a1.abc: added` (any `->` line is a regression: stop), append that output and one justification line to `$SCORE_CHANGES` under a section *Acceptance*, then `--write`. The draft, the rewritten snapshot and the *Acceptance* entry go in one commit (Step 4); the drafts stay where Step 1 put them.
- [ ] **Step 3:** `build.py` score stage (CPU): `blues_shuffle` rules pass, MIDI written; save logs under `exp_output/fundamentals_acceptance/blues/`.
- [ ] **Step 4:** Commit draft, rewritten `tests/music_spec/snapshots/style_regression_drafts.json`, the `$SCORE_CHANGES` *Acceptance* entry, logs and report in one commit with explicit paths (`feat(music): blues acceptance draft composes and checks`); run `$PY -I -m pytest tests/music_spec/test_style_regression.py -q` → PASS before committing.

### Task 45: Blues guide, cover and listening (GPU-gated)

**GPU-gated:** waits until the GPU is free (the no-voice spike and the Russian guide-singer arms run alongside). Kirill starts it.

- [ ] Guide with `--acc texture` (meta carries meter and `ace_timesignature`); ACE cover via `exp_output/ace_ru_cover/scripts/run_cover.py` (descriptive caption, e.g. "slow blues shuffle in 4/4"; the blues is 4/4-only since the slice-4 fix round); blind listening pack via `listening_pack.py`; report and backlog update.

### Task 46: jazz_standard lyrics (Russian)

- [ ] **Step 1:** `data/song_spec/lyrics/umka_jazz.ru.txt`: four 8-bar sections A A B A, about Umka, written by the lyric stage (Kimi).
- [ ] **Step 2:** Same checks as Task 43; A sections share stress patterns.
- [ ] **Step 3:** Commit.
- [ ] **Step 4: Kirill reviews lyrics.**

### Task 47: jazz_standard compose, check and symbolic render (CPU)

- [ ] As Task 44 with `--style jazz_standard`, `aaba_32`, a declared bridge key; walking bass, comping and ride rules pass; draft `jazz_ru_a1`; the snapshot rewrite and *Acceptance* entry travel in the draft's own commit exactly as in Task 44 Steps 2 and 4 (F13).

### Task 48: jazz_standard guide, cover and listening (GPU-gated)

- [ ] As Task 45; caption e.g. "medium swing jazz standard, walking bass, brushes".

### Task 49: Modal soul-jazz Umka lyrics (adapt v3 Russian)

- [ ] **Step 1:** Adapt `data/song_spec/lyrics/umka.ru.txt` (v3) into the 16-bar A A B B shape (`umka_modal.ru.txt`), same story and images, our own words; no quotation of any existing song.
- [ ] **Step 2:** Checks as Task 43; A/A and B/B pairs share stress patterns.
- [ ] **Step 3:** Commit.
- [ ] **Step 4: Kirill reviews lyrics.**

### Task 50: Modal soul-jazz compose, check and symbolic render (CPU)

- [ ] As Task 44 with `--style modal_soul_jazz`, `key: F dorian` (or the composer's Dorian choice), `vamp_16_aabb`, our own riff (default or `riff:`), even eighths with sixteenth anticipations; `soul_jazz_riff` rules pass; vocal throughout; draft `modal_ru_a1`; the snapshot rewrite and *Acceptance* entry travel in the draft's own commit exactly as in Task 44 Steps 2 and 4 (F13). Caption and filenames descriptive only.

### Task 51: Modal soul-jazz guide, cover and listening (GPU-gated)

- [ ] As Task 45; caption e.g. "1960s modal soul-jazz, Dorian piano riff, straight-eighth groove"; no artist name anywhere.

## Pre-flight rulings folded

Rulings from `.superpowers/sdd/2026-12-21-composer-fundamentals/progress.md` (*Pre-flight*): F1–F21, F23, F25–F27 adopted as proposed in `preflight.md`; F22 and F24 as ruled there. Probe numbers refer to `exp_output/composer_fundamentals_design/preflight_probes/`.

- **F1** (function table) → Task 5: functions come from music21's `romanToFunction` (values measured in q1 and listed in the task); exactly three named exceptions, each a commented branch in `harmony._function` with its reason (leading-tone chords → D; minor-key VI → T; iii and minor III/VII → colour), pinned by `test_function_exceptions_are_the_three_named`. No other hand table.
- **F2** (order of kinds) → Task 7: order written out (passing diminished only when stepwise, before applied; mixture before mediant, mediant defined by a quality change); the unreachable `C Ab C` row replaced by `C E C` (mediant); `test_order_passing_dim_vs_applied_and_mixture_vs_mediant`; Step 3 order updated.
- **F3** (`Ab7 → G`) → Tasks 6, 7, 9: one reading. With no previous chord, or a previous chord that is not T/S, it is `tritone_sub` (subV7/V); a German sixth needs an aug6 spelling or the T/S-before context, and music21 confirms the spelling (q2: Ab-C-Eb-Gb is not German, Ab-C-Eb-F# is). Task 9's aug6 test now passes `["C","Ab7","G"]`; `test_tritone_sub_seventh_may_fall` pins the other reading.
- **F4** (`staged_run.py`, PAC/IAC) → Task 8: `staged_run.py` in Files and commit; `cadence_at` reports PAC only (identical patterns) and the validator checks the declared cadence with `.matches`; `test_electro_brief.py` created with the brief captured before the change (Step 1b).
- **F5** (key interfaces) → (a) Task 12 migrates `tests/music_symbolic/test_symbolic.py`; (b) Task 3 adds `KeySpec.name`/`__str__`, used by Task 10's sidecar; (c) Task 12 builds `_shift_spec` with `dataclasses.replace`, and Tasks 21, 22, 37 each assert their field survives `build_song`.
- **F6** (Task 11) → `to_musicxml.py` minimal move listed in Task 11; G3's blue clause uses `harmony.blue_pcs(key, style)` everywhere, so blue notes over S/colour chords still count (G3 only rises).
- **F7** (`chord_menu` meanings) → Tasks 5, 13, 28, 29, 31: `chord_menu` is an override table only; the allow-list is the new `Style.allowed_kinds` (default all kinds); Task 29's message names the kind; Task 13 lists `test_styles.py`; electro brief literal lives in `test_electro_brief.py` from Task 8.
- **F8** (deceptive) → Task 6 rule (next root a semitone or whole tone above the applied chord's root, would-be target not the local tonic), Task 28 `Style.deceptive: bool = True`, Task 31 `deceptive=False` for blues.
- **F9** (`unconfirmed_message`) → Task 6: target recomputed from `r.root` inside the function; diatonic chords that are not confirmed stay diatonic.
- **F10** (`C7` on the tonic, Task 31 files) → Task 8 adds electro's `I7` menu entry (T), Task 9's blue test relies on it; Task 31 lists `harmony.py`, ties blues' stable sevenths to `VoiceLeading(sevenths_fall=False, leading_tone_rises=False)`, and adds `test_blues_sevenths_stable`.
- **F11** (`harmony.py` in Task 28) → Task 28 Files and `git add`; an `rg` check that `seventh_falls` and the old top-level `leading_tone_rises` are gone.
- **F12** (`Metre` API) → Task 18: interned constructor (`Metre(ts)` is the cached object, q6), scalar `beat0`/`beat_at`/`next_beat`, every ungrouped `n/2`, `n/4`, `n/8` signature on today's legacy rule (proved equal to `Spec.metric_weight` and `beat_length` in q8), six named groupings, defined `ValueError` texts. Task 19: callers use the scalars, the "only weight source" check is a Python test with a one-line allow-list (`phrase_corpus.weight`), `Style.meters` default is a literal. The pre-flight's (c) ruling "reject 3/8, 2/8, 5/8" was not taken: 19 tracked yue2 drafts use those meters (see *Meters the snapshot already holds*).
- **F13** (snapshot in acceptance commits) → Tasks 44, 47, 50: `--diff` must show only `added` lines, the snapshot rewrite and the *Acceptance* entry go in the draft's own commit.
- **F14** (syncopation) → Task 20: the score keeps today's definition (`meter.offbeat_held`), so `--diff` stays empty; the Longuet-Higgins & Lee measure is reported and drives the named-pattern exemption; test numbers corrected from q5 (unnamed tresillo: one syncopation, size 0.5; push: crossed 4, size 0.75; beat 2 over mid-bar: reported, not scored).
- **F15** (dataclass defaults) → Tasks 21, 28, 30: `frozenset({...})` and `field(default_factory=dict)` (q6 shows the literals raise).
- **F16** (exact onsets) → Task 22: float onsets compared within 1e-9; exact fractions in the sidecar `timing`; MIDI ticks exact.
- **F17** (minor `pcs` keeps the raised 7th) → no action; already in *Spec gaps* and Task 3.
- **F18** (marker config) → Task 40: `render_smoke` marker and `addopts = "-m 'not render_smoke'"` in `pyproject.toml`, never a `pytest.ini` (q7 shows the default deselects and `-m render_smoke` overrides).
- **F19** (partitura) → Task 33 marked deferred, not executed; revival recipe kept in the task.
- **F20** (round-trip readings) → Task 16: key problems raise; reading differences go to `score.json["roundtrip_readings"]`, reported, never raised.
- **F21** (`score.json` identity) → Task 40: parsed JSON compared after removing `meter`, `roundtrip_readings` and `feel`.
- **F22** (housekeeping) → Ledger: trailer stays "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; pushes go to `chibi-mesh-deform`; `### Task N` ids kept; 51 tasks.
- **F23** (slice-start revisions) → Ledger: the controller records them before Tasks 3, 18, 28, 35.
- **F24** (fetches through `save_source.py`) → Task 14 Step 1 and Task 32: wait for Kirill's explicit yes; nothing fetches the pages another way; Task 14's other steps may proceed with the fixture marked pending (module-level skip with the reason), and Task 17 notes the corpus rate as pending.
- **F25** (file bookkeeping) → Task 1 modifies (not creates) the topic file; Task 16 creates `test_roundtrip.py`, Task 26 modifies it; Task 17 lists `test_style_regression.py`; Task 39 commits `test_electro_texture.py` when edited.
- **F26** (spec wordings the plan departs from) → Task 1's *Spec amendments* list in `$SCORE_CHANGES` (`felt` keeps `weight_at -> float`; `Chord.triad` from intervals), noted again in Task 11.
- **F27** (feel adapters) → Task 40: `feel.apply_notes`/`apply_hits` in `feel.py`, drums JSON gains `vel` for the new textures only, electro keeps two-field items and never calls the adapters.

Found while folding, beyond the pre-flight:

- **Rank equivalence with music21 vs the spec's group rule** (q3, q4): the spec's binding "rank-equivalent" cannot hold for `2+2+3/8`, `3+2+2/8`, `2+2+2+3/8`, `4+3/4` or on the twelfth grid; folded as *strict where it holds, never inverted everywhere* (Tasks 18, 26) and a spec amendment (Task 1). **Needs Kirill's confirmation**; overruling it means changing the group rule.
- **Legacy meters in the snapshot** (yue2 drafts in 1/4, 3/8, 5/8, 7/8, 9/8): folded as the legacy rule in Task 18, replacing pre-flight F12(c)'s rejection.
- **Task 6**: diatonic chords that are not confirmed as applied keep their diatonic reading (`G7 C` stays V7), stated with F9.
