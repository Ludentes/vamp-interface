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

## Step 3: push rule and blue notes

- `styles.felt(p, next, offsets, weight_at)` is the one rule; `felt_position` applies it in eighths (stage
  validators), `Spec.felt_onsets()` in quarters with `metric_weight` (score_spec, phrase_check), `align` per
  candidate alignment. `weight()` moved to styles.py unchanged (staged re-exports it).
- Calls made: the rule only moves a syllable that is between beats (weight < 0.5); "no next syllable starts
  before p + d" is read strictly (a next syllable exactly on p + d blocks the push, as the design's test asks).
- `validate_rhythm`: stress-on-beat on felt positions, message names pushed syllables; the line's last syllable
  looks at the next line's first syllable; song-level cap after all lines pass (ruling), naming lines and
  syllables. The downbeat test needed no change (a held push leaves no onset on the downbeat).
- `rhythm_feasible(..., push_offsets=())`: a stressed syllable between beats counts as on the beat if it lasts
  (with its rest) past the beat; the last syllable may push only inside the line.
- `validate_surface`: chord at the felt position (next line's first chord across a line end) for the chord-tone,
  downbeat-dissonance and tendency-tone rules; blue notes over T or D roles are stable.
- score_spec: G3 counts blue notes in key; text, rhythm (no syncopation for pushes) and harmony (felt chord) use
  felt onsets. phrase_check: felt weight. Snapshot identical; 400 passed (tests in `test_push_rule.py`).

## Step 4: style plumbing

- `assemble()` writes `style: <name>` (always, common practice included); `compose.py` accepts the header,
  checks the name, and copies it into the `.lyrics.json` sidecar; `attach_sidecar` sets `Spec.style` (absent key
  = common practice; unknown = `ValueError` with the known names, not swallowed as a G1 mismatch). The ABC is
  unchanged. 404 passed; snapshot identical.

## Step 5: electro_swing profile

- `styles.ELECTRO_SWING` per the design table: 4/4, 115-130 bpm, sections in multiples of 8 bars, pushes
  (1.0, 0.5) capped at 0.3 per song, extensions by quality (maj +9, 6, #11; dom +9, 13; m7 +9, 11; m6 +9; dim7
  none), roles plus bII7 and bVII7 as D with `role_needs_quality`, leading tone free, seventh falls, blue notes
  (major b3 b5 b7, minor b5), syllable floor 0.11 s.
- Calls made: PAC and IAC require the last chord to be a stable tonic form (`Cadence.last_qualities` =
  maj, m, m6, m7: I, I6, I6/9, Imaj7, i, im6, im7; im(maj7) refused, as the research's final-chord rule says). A
  plain V triad is not a dominant here (dominant quality = a 7th chord), so a PAC needs V7. No extension entry for
  the plain minor triad (the table lists none). 432 passed; snapshot identical (`test_electro_swing.py`).

## Step 6: handbook section and brief

- Handbook: new section *Electro-swing* (form, chords, pushes, blue notes, patter); the *Styles* paragraph now
  names both profiles and `styles.py`.
- `staged_run`: a style's own handbook sections (beyond the common-practice ones) go into every stage's brief;
  `style_limits()` adds the profile's non-default limits to *Limits of this style*; the plan format's bpm range
  and meter list come from the profile. Probe
  `exp_output/electro_swing/probes/brief_unchanged_for_common_practice.py 4aed027` shows the common-practice
  brief is byte-identical to the pre-refactor one for every stage. 433 passed.
- Not changed: the default `--song` text still describes the nocturne; an electro-swing run must pass `--song`.

## Step 7: electro texture, drum stem, guide mode

- `accomp.py`: `STYLE_TEXTURE` / `texture_for(style)` (unknown -> ValueError naming the style), `electro_swing(song)`
  (bass root on 1, fifth on 3, octave root on the and of 4; stabs on the and of 2 and 4 via `voicing()`, raised an
  octave when that stays under the melody, tones clashing with or reaching above the melody sounding during the
  stab left out; final chord held), `drum_hits`, `check_rules_electro`, `rules_broken_electro`. `low_pitch()`
  factored out of `bass_pitch()` (same result).
- `drums.py`: numpy sine-sweep kick, noise-burst clap, `render`, `onset_count` (an envelope detector; a 5 ms RMS
  frame flapped on the 45 Hz kick cycle and counted 395 onsets for 80 beats, fixed with a 25 ms envelope and a
  100 ms refractory gap).
- `score._shift_spec` keeps `Spec.style`. `build.stage_score` picks the texture from the draft's style and logs
  `style`, `texture` and `drums`; for electro_swing: no pedal, `stage_perform` copies the score MIDI (no Pianist
  Transformer), `stage_tempo` forces `flat` (logs the flag it overrode). `stages_audio.stage_mix` adds a dry drum
  stem 6 LU under the vocal over the sung region and writes `<name>_drums.flac`.
- `exp_output/final_v3/scripts/render_guides.py` moved to `scripts/music_symbolic/guide.py`; the old path is a
  wrapper re-exporting it. New `--acc electro`: the build's piano stem + drums from the score log, RMS 6 dB under
  the vocal over the sung region; refuses a build whose score log is not electro_swing.
- Probes: `exp_output/electro_swing/probes/nocturne_unchanged.py 1af4768` (38 drafts, nocturne identical),
  `drum_stem_level.py` (score -> perform -> tempo on an electro copy of en_S2: flat tempo, no pedal, drums 6.0 LU
  under a stand-in vocal, 80 kicks). Not run: the audio stages that need OpenUtau and sfizz (vocal, piano) and a
  real guide render; the first real electro draft does that.
- 465 passed, 1 skipped; snapshot identical. Order note: the texture code was written before its test file in
  this step (the tests then failed on the onset counter and a test helper, both fixed).

## Step 8: caption

- `exp_output/final_v3/scripts/ace_common.py`: `CAPTIONS["electro_swing"]` with the design's text and a `{bpm}`
  placeholder; `caption()` fills `{bpm}` and still replaces the older captions' "66 bpm". `run_cover.py` takes it
  through its existing `choices=list(C.CAPTIONS)` (docstring line added). Tests:
  `tests/ace_cover/test_electro_caption.py` (text, bpm, all lower case so no names, old captions unchanged).
