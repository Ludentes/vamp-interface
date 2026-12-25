# Music-theory playground

A static web page: eleven lessons and a song view, playing pipeline-made versions of one song in sync.
Design: `../docs/superpowers/specs/2026-12-23-theory-playground-design.md`; the lessons: `../docs/superpowers/specs/2026-12-25-all-lessons-design.md`.
The data (`song.json`, stems) comes from the Python pipeline: see `pipeline/README.md`.

## Run

```bash
pnpm install
pnpm dev                 # http://localhost:5173
pnpm build               # dist/ runs from any static host or subfolder
pnpm preview             # serve dist/ locally
pnpm test                # unit tests
pnpm typecheck
pnpm test:e2e            # needs installed Google Chrome (the bundled Chromium may not decode AAC)
```

Audio is git-ignored: on a fresh clone build the test song first (`pipeline/README.md`). Until `public/lessons/`
exists the front page says there are no lessons; the song view is at `#/song/test-jazz`.

## Saving what listeners answer

```bash
pnpm build
python3 server/serve.py                    # http://127.0.0.1:8300, this computer only
python3 server/serve.py --host 0.0.0.0     # for the office network
python3 server/report.py                   # totals: each person counts once a question
```

The server needs only Python 3.10 or newer. Answers go to `server/answers.sqlite` (not in git). Kept: a random number per
browser, language, answers, the day. The browser keeps an answer until the server has it. On a site without this server
(`pnpm dev`, a static host) nothing is saved and the page does not say so.
Design: `../docs/superpowers/specs/2026-12-25-playground-answers-design.md`. Tests: `.venv-music/bin/python -m pytest
playground/server/tests` from the repository's root, and `e2e/answers.spec.ts` (after `pnpm build`).

## "Help us choose"

```bash
.venv-music/bin/python -m playground.pipeline.make_choose    # from the repository's root; then pnpm build
```

Blind questions at `#/choose`: three pairs, two "which genre do you hear?", and the first pair once more with its sides
swapped. `choose/questions.json` says what is asked, with which recordings, seeds and seconds. The script cuts the excerpts, makes them
equally loud and names them by a hash; `choose/key.json` (not in git) tells the report what each one is. Keep that file:
without it the answers mean nothing. The front page shows the link only where answers are saved and excerpts exist.

## Pages

- `#/` the lessons and a link to the song view.
- `#/lesson/<id>` one lesson.
- `#/song/<id>` the song step by step, then the whole song.
- `#/hood` "Under the hood": one word on its way through the networks, for people who know language models. `#/hood/words` is
  its first page. The front page links to it below the lessons.
- `#/credits` who and what the songs and the page are made with (`src/content/credits.ts`). `public/licences.txt` holds the
  library licences: run `pnpm licences` after changing dependencies.

Keyboard: space plays and pauses, number keys choose a version, left and right arrows move by a bar.

## Lesson files

Each lesson is `public/lessons/<id>.json`, and `public/lessons/index.json` lists the ids in the order shown:

```json
["dominant", "syncopation"]
```

A complete example is `src/test/fixtures/lesson-dominant.json` (a test lesson, not real content). The type is `Lesson`
in `src/types.ts`. Every text is `{ "en": "...", "ru": "..." }`.

| Field | Meaning |
|---|---|
| `song` | the id of a folder under `public/songs/`, or `{"en": id, "ru": id}` to play another song on the English page. Such songs must have the same variants, bars and chords. If the English one is missing, the Russian one plays and the page says it is sung in Russian |
| `variants` | 2 or 3 variant ids of that song; they become A, B, C in this order, and only these are downloaded |
| `focus_bars` | `[first, last]`, counted from 1 with the intro included; 4 to 8 bars. The lesson starts looping them |
| `title` | the lesson's name, shown in the browser tab |
| `question` | the heading, one line; also how the front page names the lesson |
| `listen_for` | optional; said before Play: what to attend to, without giving the answer away |
| `labels` | optional; one per variant, in order, meaning first ("Pulls home (dominant)"). Shown after the answer; without it the song's own labels are used |
| `listening_question` | asked before anything is explained |
| `choices` | answers to it; none is scored. Each says what it means ("A sounds finished" / «Законченно звучит A»), never a bare letter, which would read as a version switch. Refer to versions as A and B: their names are hidden until the answer. An optional `reply` (en, ru) on a choice is shown to whoever picks it: connect their answer to what A and B do, without scoring it |
| `explanation` | blocks of `{ "text": ..., "claims": [...] }`, shown after an answer or "skip" |
| `term` | optional `{ "name": ..., "meaning": ... }`, shown after the score |
| `change_question` | the line above the choice of version for the whole song |
| `check` | optional `{ "en": ..., "ru": ... }`: a last step, "Try your ear" / «Проверьте себя», after "change it yourself". Its button plays the whole song from the start in the lesson's first version |
| `check_answer` | optional `{ "en": ..., "ru": ... }`, only with `check`: the answer to that step, shown on request behind "Show the answer" / «Показать ответ» |
| `hide_chords` | optional `true`: the score leaves out the chord row, its legend lines and the current-chord line; notes, beats and syllables stay |

A claim is `{ "from": "variants[0].chords[6].roman", "value": "V7" }`: a path in `song.json` and the value the text
relies on. `variants[n]` counts the variants **of the song**, not of the lesson. `pnpm test` checks every file in
`public/lessons/` (shape, variants, bars, claims), so give each factual sentence its claim.

Unknown extra fields are ignored.

## "Under the hood"

Texts are written by hand in `public/hood/<id>.json`; numbers come from `public/hood/<id>.data.json`, which
`pipeline/export_hood.py` reads out of the number guide's own files. Do not edit the numbers by hand. The sounds
(`public/hood/words_*.m4a`) are not in git: make them with `.venv-music/bin/python -m playground.pipeline.export_hood --sounds`.
Without them the page says so and still shows its numbers.

- Every text is `{ "en", "ru", "claims" }`. Each number written in digits needs a claim, `{ "from": "songs[0].words.A",
  "value": 94 }`, in the data file of the same page; `pipeline/tests/test_hood.py` checks that, and that both languages say the
  same numbers. A text that is empty in one language is left out there.
- The export stops if its numbers differ from the table in `docs/number-guide/generator.md`.
- Layers and heads count from 0, as in the code.
- `src/hood/HeadMap.tsx` gets plain numbers and knows no files.
- Answers on these pages are not sent to the answer server.

## What the page takes from song.json

- Switching language on a lesson or song page loads the other song from scratch (playback stops, the lesson starts over
  on the same bars). The song page finds the pair in the lessons' `song` fields.
- A version's `stems` always have `band`. `voice` may be missing: then `band` is a finished recording, the player has one
  track, and the lesson shows no volume sliders.
- A version with `lesson_only: true` is for lessons: the song page neither lists nor downloads it.
- A song with an empty `steps` is for lessons only; the lesson then has no link to the song page.
- `language` (`"ru"` or `"en"`, what is sung; taken as `ru` when absent) decides whether the English page says the song
  is sung in Russian.
- `title` (optional) heads the song view.
- The score shows four bars around the playhead: chords as blocks whose height is how much they want to move on
  (`function`: `T` low, `D` high, the rest between), labelled with `plain`; sung notes on a grid of beats and bars;
  syllables. `roman` and `symbol` appear only after "Show chord names".
- A chord that the compared version does not have gets a dashed outline and a ◆. A note that starts at another time or
  on another pitch gets a diamond head, with an empty outline where the other version has it; a note that only got
  longer or shorter is not marked. A is compared with all the others, B and C with A.
- Under a lesson's score are the current version's `checks` marked `new`; none when `hide_chords`, and none on the song
  page. The song page has no A/B letters: its versions go by their labels.
- Music terms, labels and which words to avoid, in both languages: `docs/guides/playground-glossary.md`.
- The legend explains the "colour", "stop", "pull" and "pull elsewhere" blocks only while one is on screen
  (matched on `plain.en`). Chord names, when asked for, are the `symbol`.
- The song view shows `steps[]` in order; `**` is stripped, and a step with `files` gets a player for each. A step
  shows its title, one line and its audio; `chosen`, `why`, `sound` and `alternatives` open on request.
- The line is the step's `summary` (`{en, ru}`, optional) if it has one. Without it, a hand-written line from
  `src/content/stepLines.ts`, used only while `chosen.en` still says what the line rests on; else the first sentence of
  `chosen`.
- The front page gives the length of the recording (the stems' `length_s`), as the players do.

The browser tests leave screenshots in `test-results/screens/`.
