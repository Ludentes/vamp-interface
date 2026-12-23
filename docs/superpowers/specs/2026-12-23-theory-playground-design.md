# Music-theory playground: design

Status: draft written while Kirill sleeps ("You can start on the product as well", 2026-12-23). Items marked **Ruling**
are the author's choices and are open to change.
Path: architectural (a new application). Background: `docs/research/2026-12-22-music-theory-playground-idea.md`,
`docs/research/2026-12-22-theory-playground-prior-art.md`.

## What it is

A web page where you learn one idea of music theory by changing it in a whole song and hearing the difference. First
listeners: Kirill, who has "ton of trouble" with syncopation and still does not know what a dominant chord is, and
people he sends the link to. They have no music training and no setup. Nothing is sold.

Decided by Kirill:
- shareable from the start;
- score and sung guide are produced live, by an ordinary server; ACE songs on request come later;
- change one thing and hear the difference, on a whole composition;
- every choice explained, the user can make it, and every intermediate result can be played.

**Ruling: start from one concept, with the song view behind it.** — it was asked and not answered; research supports a
single-concept entry, and Kirill's words describe the whole pipeline, so both are kept — if wrong, the lesson page is
skipped and the song view becomes the front page.

**Ruling: a web app in this repo, `playground/`, in English and Russian.** — shareable by link; the songs are Russian and
the project documents are English — if wrong, the folder moves and one text file is dropped.

## Slices

1. **Static lessons (this spec builds it).** Two lessons and the song view, on audio made in advance by our pipeline.
   Files only, so it can be hosted anywhere. It is not yet Kirill's full "first version": changes are chosen from a set.
2. **Live changes.** A small job server runs the same variant builder for changes outside the set.
3. **ACE on request**, through a GPU queue.

Slice 1 fixes the data format that slices 2 and 3 fill, so the page does not change when a server appears behind it.

## The two lessons

Both use the new jazz song (`exp_output/fundamentals_acceptance/jazz_rewrite/`).

- **What does a dominant chord do?** The same song with the chord before each arrival home changed: the dominant (V7), the
  subdominant (IV), and home already there (I, so nothing pulls). Melody, words and rhythm are the same.
- **What is syncopation?** The same words, chords and pitches with the accents on the beat ("square") and moved off it.
  The band, its swing and its audio file are identical in both; only the sung line moves. Swing on and off is left for
  later: feel lives in the style, not in the draft, so it needs a change to the composer.

Order inside a lesson, from the contrasting-cases research:
1. A one-line question. No explanation yet.
2. Play. A, B (and C) run in sync, and switching keeps the position. Start with the 4–8 bars where the difference is;
   "whole song" is one tap away.
3. A listening question ("Which one sounds finished?"). Any answer is fine; it is not scored.
4. The explanation: what changed, shown on the notes at that spot, in plain words, then the term.
5. "Change it yourself": choose the option at each place it occurs (slice 1: for the whole song only).
6. "See the whole song": the song view.

## The song view

The pipeline as a row of steps: idea, form, key and chords, rhythm, words, melody, band, sung guide, finished song. Each
step shows what was chosen, why, the alternatives considered, and a player for what exists at that point: chords alone;
rhythm on one note; melody; with band; sung; the ACE cover. Steps without audio show text.

## Run record: saving a song step by step

Every song run is saved as a **run record**, the source for the song view:

`exp_output/pipeline_runs/<date>-<song>/run.json`
- `song`: title, language, style, key, bpm, metre;
- `steps[]`: `id`, `title`, `chosen`, `why`, `alternatives[]` (`what`, `effect`), `artefacts[]` (`path`, `kind`,
  `sha256`), `commit`.

The writer's `steps/*.md` and the build's `logs/score.json` feed it. Text and JSON are committed; audio is git-ignored and
listed with its checksum. A missing artefact is recorded as missing, never skipped.

## Data the page reads

`playground/public/songs/<song>/song.json`, written by the exporter:
- `bpm`, `metre`, `sections[]`, `bars`;
- `variants[]`: `id`, `label`, `changes` (which decision, from, to), `chords[]` (`onset_q`, `symbol`, `roman`,
  `function`), `melody[]` (`onset_q`, `dur_q`, `pitch`, `syllable`, `stressed`), `stems` (`band`, `voice`: file and
  length), `checks[]` (what the composer's validators say about this variant, in plain words);
- `steps[]` from the run record, with playable files.

`playground/public/lessons/<id>.json`: song, variant ids, focus bars, question, choices, explanation blocks, each in
`en` and `ru`. Every factual claim in an explanation names the field it comes from (`from: "chords[12].roman"`), and the
exporter's test fails if the field is absent or has another value. No text is generated by an LLM at run time.

## Parts

- **Variant builder** (`playground/pipeline/variants.py`): takes a `.lead` and one change (`dominant=IV`, `dominant=I`,
  `rhythm=<other lead>`), returns a new draft, and refuses if anything except the named field differs.
- **Exporter** (`playground/pipeline/export.py`): build directory to `song.json` and stems. Reads Roman numerals and
  functions from `scripts/music_spec` harmony code, not its own table.
- **Player** (`playground/src/player`): loads all variants' stems, starts them on one clock, switches with a 30 ms
  crossfade; seek, loop of the focus bars, voice and band volume.
- **Score strip** (`playground/src/score`): a piano-roll of melody, chords and syllables with a playhead. Notes that
  differ from the compared variant are marked by shape as well as colour.
- **Lesson page** and **song view**.

**Ruling: pre-rendered stems and not a browser synthesiser.** — the pipeline's own sound, the sung guide included, and
the server in slice 2 returns the same kind of file — if wrong, the player gets a second source.

Rhythm variants differ in the voice stem and dominant variants may keep it; every variant has the same length in
quarters and the same bpm, or the exporter refuses it, because sync depends on it.

**Ruling: Vite, React, TypeScript, Tailwind and shadcn/ui, with pnpm.** — Kirill uses shadcn and pnpm everywhere; a
static build needs no server — if wrong, only the shell is replaced.

## When things go wrong

- A stem fails to load: that variant is disabled with a message; the others play.
- The browser blocks audio before a tap: playback starts only from the Play button.
- Phones: one column, all controls reachable at 360 px, stems as compressed audio, under 3 MB per variant.
- A variant breaks a composer rule: that is content. The song still builds, and the page says what broke.
- Keyboard and screen-reader use: play, switch and seek work from the keyboard; the current chord is text.

## Tests

- Variant builder: changing the dominant alters only chords; changing the rhythm alters only onsets and lengths; wrong
  places are refused.
- Exporter: against a real build; unequal lengths are refused; every explanation claim resolves.
- Player: switching keeps the position within 20 ms (fake clock in unit tests; one browser check with real audio).
- One browser run of each lesson on desktop and at 360 px.

## Out of scope

Accounts, saving, payments, uploading songs, free note editing, LLM chat, live rendering and ACE rendering.

## Risks

- The new jazz song may fail Kirill's ear. Lessons name a song by id, so another song can be exported in its place.
- The sung guide sounds synthetic. The voice volume control and a melody-only step help.
- Swapping V7 for IV under an unchanged melody can clash. The clash is reported in `checks`; if it hides the lesson's
  point, the focus bars are chosen elsewhere.

## Settled after the builder check (2026-12-23)

- **Song not ready:** the code is built and tested against the existing jazz build
  (`exp_output/fundamentals_acceptance/spike_gap_band/builds/jazz_ru_a1_tr5_pexp60fixvib`), used as a test song only.
  Lesson texts, focus bars and claims are written once the new song's notes exist. Kirill's ear decides whether they
  stay, not whether the code is built.
- **Syncopation:** two variants, square and displaced, over the same swung band. The songwriter delivers the square
  draft. If the texture engine places the band differently for the two drafts, both use the displaced draft's band stem.
- **Dominant:** the chord right before each arrival on the local home chord is replaced, bridge included, added outro
  excluded. In ii–V–I the ii stays; ii–IV–I is still two "away" chords and no pull. If that contrast is weak by ear, the
  focus bars move to a place where I or vi comes before V.
- **Chord names:** the exporter reloads the draft for sections and keys, applies the build's transposition, and calls
  `harmony.analyse`; `score.json` alone has only times and symbols.
- **Step files:** the songwriter was asked for `steps/*.md` after the brief was written; the brief alone does not show it.
- **Song view in slice 1:** text in both languages from the step files, plus these players: chords alone, rhythm on one
  note, melody on piano, band, sung guide with band, and the ACE cover if one exists. The first three are small MIDI
  files rendered with the same piano.
- **Ruling: nothing goes online.** Slice 1 ends with a folder that runs from any static host and a local command to try
  it. — publishing the song and the page is Kirill's step — if wrong, one upload is missing.
