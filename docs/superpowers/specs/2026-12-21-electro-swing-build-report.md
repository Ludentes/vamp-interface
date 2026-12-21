---
status: live
topic: music-generation
---

# Electro-swing profile, stage 1: build report

Branch `electro-swing-profile` (from `chibi-mesh-deform` at 3734e78), worktree
`.claude/worktrees/agent-a23331da9437ef919`. Design: `2026-12-21-electro-swing-profile-design.md` (its *Builder
check: rulings* applied). Step-by-step notes: `2026-12-21-electro-swing-progress.md`. Not pushed, not merged.

## Commits

| Step | Commit | What |
|---|---|---|
| 0 | 4aed027 | regression snapshot (`scripts/music_spec/style_regression.py`, three snapshots, `test_style_regression.py`) |
| 1 | 0abe5f1 | style profiles moved to `scripts/music_spec/styles.py`; `staged` re-exports them |
| 2 | c9552a3 | new `Style` fields: meters, bpm range, start on tonic, section multiple, extensions by quality, `role_needs_quality`, blue notes, syllable floor, push offsets and cap; `Cadence.last_qualities` |
| 3 | 4c8c2b9 | push rule (`felt`, `felt_position`) and blue notes in the validators, `score_spec`, `phrase_check`, `align` |
| 4 | b3abf78 | `style:` in the lead sheet, the sidecar and `Spec.style`; unknown styles refused |
| 5 | 93f80a1 | the `electro_swing` profile |
| 6 | 1af4768 | handbook section *Electro-swing*; the staged brief carries a style's limits and its own section |
| 7 | a329194 | electro texture (bass, stabs), numpy drum stem, texture chosen by style, `guide.py --acc electro` |
| 8 | 786cc50 | `electro_swing` caption in `ace_common.CAPTIONS` |

## Tests

`uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with mido
--with librosa --with soundfile --with scipy --with torch python -I -m pytest tests/music_spec tests/music_symbolic
tests/ace_cover -q`: 337 passed and 1 skipped before any change; 469 passed and 1 skipped at the end. The
regression snapshot (`python -m scripts.music_spec.style_regression`) was identical after every step.

Every case in the design's *Testing* section has a test: regression (`test_style_regression.py`), push rule and
validator cases (`test_push_rule.py`, `test_electro_swing.py`), blue notes, syllable floor, harmony
(`test_electro_swing.py`), accompaniment and drum onset count (`tests/music_symbolic/test_electro_texture.py`),
plumbing (`test_styles.py`). Caption: `tests/ace_cover/test_electro_caption.py`.

## Deviations and calls

- **Environment.** The project env does not build (dlib fails to compile), so `uv run pytest` as in the brief
  cannot run; every run used the `--no-project` line above. With librosa in that env the two adherence tests the
  brief expected to fail (librosa missing) pass.
- `stable_extensions` is kept beside the new `extensions` (an existing test sets it); `chord_tones` takes both.
- Common-practice messages and briefs are byte-identical to before (snapshot, and the probe
  `exp_output/electro_swing/probes/brief_unchanged_for_common_practice.py 4aed027`).
- A push is only between beats (a stressed syllable already on a beat is never "pushed"), and the next syllable must
  start strictly after the beat it is pushed onto. A line's last syllable may push only inside its own line.
- `assemble` always writes `style:` in the lead sheet.
- PAC and IAC require a stable tonic as the last chord (maj, m, m6, m7: I, I6, I6/9, Imaj7, i, im6, im7); IAC is
  kept from common practice. A plain V triad is not a dominant under `role_needs_quality`, so a PAC needs V7.
- The plain minor triad gets no extensions (the design table lists none for it).
- Bass plays the chord root (not a slash bass), as the design says. Stabs are a sixteenth long, voiced by
  `voicing()` (3 voices), raised an octave when that stays MELODY_GAP under the melody and under C5; a stab tone
  that clashes with, or reaches above, the melody sounding during the stab is left out. The last chord is held
  (root and a 4-voice voicing). The instrumental melody, if the draft has one, is played as written.
- An electro_swing build skips Pianist Transformer (the score MIDI is copied as the performance), uses no pedal,
  and forces the `flat` tempo map whatever `--tempo` says (the overridden flag is logged as `tempo_flag`).
- Drums are mixed dry (no reverb) 6 LU under the vocal over the sung region in `stage_mix`; in the guide they are
  6 dB under the vocal by RMS over the sung region. The guide synthesizes the drums from the score log rather than
  reading the build's drum stem, so it works for builds stopped before the mix.
- The caption template uses a `{bpm}` placeholder; `caption()` still replaces "66 bpm" for the older captions.
- Step 7's code was written before its test file (the tests followed in the same commit). Everything else was test
  first.

## Probes and helpers kept

- `scripts/music_spec/style_regression.py` (snapshot writer and checker).
- `exp_output/electro_swing/probes/brief_unchanged_for_common_practice.py`: common-practice brief identical to 4aed027.
- `exp_output/electro_swing/probes/nocturne_unchanged.py`: nocturne accompaniment identical on 38 committed drafts.
- `exp_output/electro_swing/probes/drum_stem_level.py` and its `out/drum_stem_level/result.json`: score, perform
  and tempo stages on an electro copy of en_S2: flat tempo, no pedal, 80 kicks, drums 6.0 LU under a stand-in
  vocal. Build outputs other than the result are git-ignored.

## Open issues

- No real electro-swing draft exists yet, so the vocal and piano stages (OpenUtau, sfizz), a full mix and a real
  `--acc electro` guide were not run. The first `staged_run.py --style electro_swing` draft is the end-to-end test.
- `staged_run.py`'s default `--song` text still describes the nocturne; an electro-swing run must pass `--song`.
- The independent code review (the project's standing rule) has not been run on this branch.
- QC (`qc.py`) does not look at the drum stem; piano onset sync is measured on bass and stabs, which is fine for a
  flat tempo but untested on a real render.
- Existing captions in `ace_common.CAPTIONS` contain a composer's name (pre-existing, not touched).
