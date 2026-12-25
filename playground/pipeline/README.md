# Playground pipeline

Turns a lead sheet and a build into the files the page reads. Run everything from the repo root with `.venv-music`.

```bash
.venv-music/bin/python -m pytest playground/pipeline/tests -q
.venv-music/bin/python -m playground.pipeline.make_song                         # public/songs/umka-jazz, the lessons' song
.venv-music/bin/python -m playground.pipeline.make_song --texts-only            # step texts only; no audio touched
.venv-music/bin/python -m playground.pipeline.make_song --song umka-jazz-en     # the second song, once it has a recipe
.venv-music/bin/python -m playground.pipeline.make_lesson_songs                 # the blues and the genre tune, only for lessons
.venv-music/bin/python -m playground.pipeline.make_test_song    # public/songs/test-jazz, the tests' song
```

The songs also need sung builds and recordings under `exp_output/pipeline_runs/` (read only; the recipes name them). The lesson
tests read the exported audio, so run `make_song` (for both songs) and `make_lesson_songs` before the tests on a fresh clone. A built site (`pnpm build`) does
not carry `test-jazz`.

The tests and the test song need the local build `exp_output/fundamentals_acceptance/spike_gap_band/builds/jazz_ru_a1_tr5_pexp60fixvib`
(its audio is git-ignored), sfizz, Salamander and ffmpeg. All CPU.

## Modules

- `variants.py`: a draft with one decision changed; refuses any other difference.
- `lesson_leads.py`, `lesson_variants.py`: the lead sheets of the lesson versions, each made by one rule (major, half close,
  surprise, straight, no motif, same middle, wrong stress, no blue notes). Written to `work/<id>/leads/`.
- `voice.py`: puts a voice from two sung builds together, cut only in rests.
- `make_lesson_songs.py`: exports the songs described by `work/<id>/lesson_song.json`: kind `blues` (sung builds under a
  shared band) or `genres` (finished recordings at one loudness, one stem each).
- `export.py`: build directory to variant and `song.json`; `resolve` for lesson claims.
- `export_hood.py`: numbers and sounds of "Under the hood", from the number guide's files. Numbers need the saved trace
  (`exp_output/number_guide/chiA_s6/trace.pt`, not in git); `--sounds` needs only the takes.
- `run_record.py`: `run.json` from step files and artefacts. The step file format is in its docstring.
- `render_steps.py`: chords, rhythm and melody on the build's piano.
- `make_test_song.py`: the recipe for the test song; its drafts and run record are in `work/test-jazz/`.
- `make_song.py`: exports a song described by `work/<id>/recipe.json` (fields in its docstring); drafts, own step files
  and run record are in `work/<id>/`. A second song (`umka-jazz-en`) needs its own recipe, `steps/` and `final/`, and
  `same_form_as`, which refuses a song whose variants, bars, sections or chords differ. To add a
  step (the ACE cover), add a step file in `work/umka-jazz/steps/` and its files in `playable`.

## song.json

Times named `*_q` are quarters from the start of the built song, intro included. Stem and step files are relative to the
folder of `song.json`. All stems start at time zero.

- Top: `id`, `title` (`en`, `ru`; from the run record's `song.title`, both required), `language` (what is sung), `bpm`, `metre` (`"4/4"`), `bars` (a count), `length_q`, `sections[]` (`name`, `onset_q`), `variants[]`,
  `steps[]`.
- `variants[]`: `id`, `label` (`en`, `ru`), `changes` (`{}` for the original, else `decision`, `from`, `to`),
  `chords[]` (`onset_q`, `symbol`, `roman`, `function`: `T`, `S`, `D`, `colour`, `passing`, `embellishing`; `plain`
  (`en`, `ru`: home, away, pull home, pull, pull elsewhere, colour, passing, ornament; a dominant says "pull home" only when in
  this variant it goes to the local tonic chord, else "pull" if it is the key's own dominant and "pull elsewhere" if
  it is another chord's, also when that tonic is itself a seventh chord, as the blues' I7 is; a
  tonic in second inversion is not home yet, and the chord after it decides); `arrival`, only on the chords of a way home: `role` (`prepare`, `approach`, `home`), `key` (the home
  chord's), `roman` (in that key)),
  `melody[]` (`onset_q`, `dur_q`, `pitch` MIDI, `syllable`, `stressed`), `stems` (`band`, `voice`: `file`,
  `length_s`), `checks[]` (`en`, `ru`, `new`: the original does not have it).
- `lesson_only: true` on a variant: only lessons play it. `stems.voice` is absent for a finished recording.
- A melody `syllable` of `"_"` continues the syllable before it (a melisma). Breaths are left out.
- Variants may point at the same stem file.
- `steps[]`: `id`, `title`, `chosen`, `why`, `sound` (each `en`, `ru`), `alternatives[]` (`what`, `effect`), `files[]`
  (`file`, `length_s`). `sound` and `alternatives` may be empty.

Stems are at mix level, before the master bus: together they are about 5 dB quieter than the mastered file.
