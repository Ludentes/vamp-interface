# Music-theory playground

A static web page: two lessons and a song view, playing pipeline-made versions of one song in sync.
Design: `../docs/superpowers/specs/2026-12-23-theory-playground-design.md`.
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

## Pages

- `#/` the lessons and a link to the song view.
- `#/lesson/<id>` one lesson.
- `#/song/<id>` the song step by step, then the whole song.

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
| `song` | folder name under `public/songs/` |
| `variants` | 2 or 3 variant ids of that song; they become A, B, C in this order, and only these are downloaded |
| `focus_bars` | `[first, last]`, counted from 1 with the intro included; 4 to 8 bars. The lesson starts looping them |
| `title` | the lesson's name; not shown on the page yet |
| `question` | the heading, one line |
| `listening_question` | asked before anything is explained |
| `choices` | answers to it; none is scored. Refer to versions as A and B: their real names are hidden until the answer |
| `explanation` | blocks of `{ "text": ..., "claims": [...] }`, shown after an answer or "skip" |
| `term` | optional `{ "name": ..., "meaning": ... }`, shown after the score |
| `change_question` | the line above the choice of version for the whole song |

A claim is `{ "from": "variants[0].chords[6].roman", "value": "V7" }`: a path in `song.json` and the value the text
relies on. `variants[n]` counts the variants **of the song**, not of the lesson. `pnpm test` checks every file in
`public/lessons/` (shape, variants, bars, claims), so give each factual sentence its claim.

Unknown extra fields are ignored.

## What the page takes from song.json

- The score shows four bars around the playhead: chords as blocks whose height is the distance from home (`function`:
  `T` home, `S` and others away, `D` pull), labelled with `plain` and then `roman`; sung notes; syllables.
- A chord or note that the compared variant does not have gets a dashed outline, and chords also a ◆.
- `checks` of the current version are listed under the score; those marked `new` are pointed out.
- The song view shows `steps[]` in order; `**` is stripped, and a step with `files` gets a player for each.
