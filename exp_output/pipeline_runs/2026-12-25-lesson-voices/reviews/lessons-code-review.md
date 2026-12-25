# Code review: the eight lessons (uncommitted, 2026-12-25)

Scope: the pipeline, `build.py --feel` and web files named in the brief. Lesson texts were not reviewed. No code or git state was changed.

**Result: no must-fix defect. Four should-fix findings, six minor ones.** No wrong audio/score pairing was found in the Russian jazz and blues.
English was not checkable: its jazz export was still running and `umka-blues-en` and `umka-genres-en` did not exist.

## Should fix

### A red test: the bar-26 chord does not exist in `same-middle`
- `playground/pipeline/tests/test_lessons.py`, `test_every_chord_before_a_pull_home_has_a_plain_name_and_none_is_left_as_colour`.
- The loop skips only `major`. `same-middle` has the verse's chords in bars 19-26, so bar 26 is Em6 and `named[26, "F#m7b5"]` raises `KeyError`.
- Seen on the freshly exported `umka-jazz`. The real file cannot show it yet, because it stops at collection (see *Minor*).
- Fix: skip the F#m7b5 assertion for `same-middle`, and keep the "no colour" assertion for it.

### `spanned_base` does not check that the joined voice sings its score
- `playground/pipeline/voice.py`, `spanned_base`; used by `make_song.lesson_versions` for `major` and `same-middle`.
- It copies the score of `sings` whatever `base` and `other` sing. `check_sung` then compares that copy with the lead, so it cannot see a wrong join. `splice` (used for `open-end`) does check.
- Scenario: the original's middle is rewritten and re-sung, but `major` is not. The `major` version then plays the new middle under the old written melody and band, and the export accepts it.
- Verified: `probe_span_unchecked.py` gets a voice singing 60 70 70 60 accepted with a score saying 60 64 64 60. The same probe shows all four real joins (both languages) are right today.
- Fix: build the expected notes (`base` outside the span, `other` inside) and refuse unless they equal the notes of `sings`. Compare `bpm` too.

### Nothing ties a genre recording to the melody shown with it
- `playground/pipeline/make_lesson_songs.py`, `genres` and `recording_stem`: only the length is checked.
- `test_the_genres_share_every_note_and_have_only_recordings`: its melody half cannot fail, since `genres` puts the same `score` into every variant.
- `test_the_genre_plans_use_one_seed_and_differ_only_in_the_description` compares file names only.
- Scenario: a take from another guide, lyric or seed is saved under the expected name. It plays under the wrong notes and all tests pass.
- Checked by reading. The Russian rock take's record does name the right guide, lyrics and seed.
- Fix: read `takes/<tag>.json`. Require one `guide`, `lyrics_file` and `seed` for the three, a guide made from `plan["sung"]`, and different `caption` values.

### A missing lesson voice stops the export halfway, after public files are overwritten
- `playground/pipeline/make_song.py`, `main`: the check before the work covers `base`, `square_base` and `open_base`, not the five `lesson_builds`.
- Scenario: one sung build is missing (`blues_en_original` crashed like this today). The five older versions are built and their stems written to `public/songs/<id>/`; then a raw traceback. `song.json` is still the old one, so if a lead had changed, the page plays new audio under old notes.
- Checked by reading.
- Fix: add the five lesson builds to that check. `make_lesson_songs` needs the same check for `sung` and `recording`.

## Minor

- **`export.py`, `_chords`, the new "vi" rule.** `startswith("i")` is meant for the local home chord but also matches `ii7`. A vi that prepares the next key (Am7 D7 | G, from C) is still called "home". Verified with `probe_vi_prepare.py`; it was "home" before this change too, and no published chord is affected. Fix: exempt only when the arrival's Roman numeral is degree one.
- **`umka-genres` was exported before that rule.** Its Am (vi) is still "home" in `song.json`. The lesson hides chords, so nobody sees it. Export it again.
- **`make_song.lesson_versions` does not check that `work/<id>/leads/` is current.** `variants` does check `open`. If a chord of the song's lead changes, `surprise`, `half-close`, `major`, `same-middle` and `straight` keep the old chords and export. Only `test_the_written_leads_are_what_the_builders_give` would notice.
- **`test_lessons.py`, `played()`** reads every `song.json` at import. One song not exported stops the whole file, the three older lessons included. pytest also warns that it is a generator. `playground/pipeline/README.md` names only `make_song` as needed before the tests; `make_lesson_songs` is needed too.
- **`recording_stem`'s docstring** says recordings are "cut or refused so that all versions last the same". Nothing is cut and versions are not compared. The three Russian ones are all 45.2 s. Correct the docstring or compare the lengths.
- **The run's `README.md`** says `builds/` is not in git. Only the audio in it is ignored: about 950 small files of this run show as untracked. Add an ignore rule, or stage by name.

## Checked, no defect found

- **Thread pool:** each version has its own build folder, draft name and temporary folder; `compose.build` has no shared state that I found. The Russian export finished with it.
- **Voice against notes:** `probe_voice_pitch.py` measured the exported voices of all 12 Russian jazz and both blues versions. 89-98% of the longer notes are within 0.6 semitone of the written pitch, octaves ignored.
- **Transposition and feel** of the sung builds match the versions they are used for, in both languages.
- **Missing `stems.voice`:** the parser, engine, lesson and home page handle it. Type check clean; 123 tests in the three changed web test files pass.
- **`lesson_only`:** the song page neither lists nor downloads these versions; lessons download only their own.
- **`--feel`:** a resumed build keeps the logged feel and refuses another.
- **Tests run:** 45 pass in `test_lesson_variants`, `test_make_lesson_songs`, `test_build_feel` and `test_voice`. A Russian-only copy of `test_lessons.py` gives 71 passed and 5 failed: the red test above, and four that need `umka-blues-en`.
- **Complexity:** nothing worth removing.

## Not checked

- The English exports, and the genre recordings against their notes by ear or by measurement.
- The pages in a real browser.

## Probes

`probe_span_unchecked.py`, `probe_vi_prepare.py`, `probe_voice_pitch.py`, `probe_test_lessons_ru.py` (a copy of `test_lessons.py` limited to exported Russian songs; run with `-k "not en"`). All run from the repo root and write nothing to the repo.
