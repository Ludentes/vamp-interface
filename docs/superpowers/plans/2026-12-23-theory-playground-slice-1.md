# Theory playground, slice 1: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use checkboxes.

**Goal:** a static web page with two lessons and a song view, playing pipeline-made variants of one song in sync.

**Architecture:** Python in `playground/pipeline/` turns a draft into variants, builds them with the existing pipeline and
writes `playground/public/songs/<id>/` (JSON and audio). A static React app reads only those files.

**Tech stack:** Python in `.venv-music`; Vite, React, TypeScript, Tailwind, shadcn/ui, Vitest, Playwright, pnpm.

**Spec:** `docs/superpowers/specs/2026-12-23-theory-playground-design.md`

## Global constraints

- Do not change `scripts/`, `data/` or existing files in `exp_output/`; import from `scripts.*`.
- Audio is git-ignored and never force-added; `playground/dist`, `node_modules` are ignored.
- All variants of a song: same bpm and same length in quarters, or the exporter refuses.
- UI text in `en` and `ru`. No LLM text at run time. No tracking, no external requests, fonts bundled.
- Stem audio per variant under 3 MB (one shared band stem counts once per variant).
- Nothing is published or deployed.
- Python tests: `.venv-music/bin/python -m pytest playground/pipeline/tests -q`. UI tests: `pnpm test`.
- No numbered headings in markdown documents.

## Review focus

- Browser tab in the background, then back: variants stay in sync.
- Pressing a variant button before loading finishes: disabled with a message, no silent failure.
- A stem missing or cut short: that variant is disabled, the others play.
- A draft with no dominant before home: the variant builder says so and does not write an identical "variant".
- Seeking or switching during the focus loop: stays inside the loop.

### Task 1: Variant builder

**Files:** create `playground/pipeline/{__init__,variants}.py`, `playground/pipeline/tests/test_variants.py`

**Interfaces:**
- `arrivals(lead_text: str) -> list[Arrival]`; `Arrival(line: int, chord_index: int, before: str, home: str, key: str)`:
  each place where a dominant-function chord is followed by the local tonic, by `harmony.analyse`.
- `with_dominant(lead_text: str, to: Literal["IV","I"]) -> str`: replaces the chord before each arrival, keeping the
  home chord's colour (maj7 stays maj7; IV is maj7 in a major key, m7 in a minor key).
- `check_same_except(a: str, b: str, field: Literal["chords","rhythm"]) -> None`: raises `VariantError` naming the first
  other difference. "rhythm" allows only onsets and lengths of notes and rests; syllables, pitches and chords must match.
- `class VariantError(ValueError)`.

- [ ] Tests first: on the jazz draft, `with_dominant(text, "IV")` changes only the listed chords and compiles with
  `scripts.music_spec.compose.build`; the bridge uses its own key; a vamp draft (`modal_ru_a1.lead`) with no dominant
  raises `VariantError`; `check_same_except` accepts a moved accent and refuses a changed pitch, word or chord.
- [ ] Implement, run, commit `feat(playground): variant builder`.

### Task 2: Exporter and run record

**Files:** create `playground/pipeline/{export,run_record,render_steps}.py`, tests beside them, `playground/pipeline/README.md`

**Interfaces:**
- `export_variant(build_dir: Path, lead: Path, out: Path, variant_id: str, label: dict[str,str], changes: dict) -> dict`:
  the variant object of the spec's *Data the page reads*; times in quarters from the start of the built song; `roman`
  and `function` from `harmony.analyse` in the local key after the build's transposition.
- `export_song(song_id: str, variants: list[dict], steps: list[dict], out: Path, share_band_from: str | None) -> Path`:
  writes `song.json`; raises `ExportError` on unequal bpm or length.
- `encode(src: Path, dst: Path) -> None`: ffmpeg to stereo AAC in `.m4a`, 128 kbit/s, exact start (no added delay
  over 5 ms against the source; test it by cross-correlation).
- `write_run(song_dir: Path, meta: dict, steps_dir: Path, artefacts: dict[str, list[Path]]) -> Path`: `run.json` with
  checksums; missing files get `"missing": true`.
- `render_midi_steps(build_dir: Path, out: Path) -> dict[str, Path]`: `chords`, `rhythm`, `melody` played with the
  build's sfizz piano call.
- `resolve(song: dict, path: str) -> object` for claims such as `variants[0].chords[12].roman`.

- [ ] Tests first, on the spike build: chord count and first Roman numeral; stressed syllables match the lyric file;
  unequal length refused; a missing artefact listed; the encode delay; `resolve` fails on an absent field.
- [ ] Implement; export the old jazz as `public/songs/test-jazz` with `original` and `dominant-iv`; commit
  `feat(playground): export variants, stems and run records`.

### Task 3: App shell and synchronised player

**Files:** create the Vite app in `playground/` (`package.json`, `src/`), `src/player/{engine,usePlayer}.ts`, tests

**Interfaces:**
- `class PlayerEngine { load(song): Promise<void>; play(); pause(); seek(q: number); setVariant(id: string);
  setLoop(range: [number, number] | null); setGain(part: "voice" | "band", v: number); readonly state }`; times in
  quarters; `state: { status, positionQ, variantId, loop, failed: string[] }`.
- `src/types.ts`: the types of `song.json` and lesson files, checked against the exporter's output in a test.

- [ ] Tests first with a fake audio context: all stems start on one clock time; switching keeps the position; loop wrap;
  a failed stem disables only its variant; loading state.
- [ ] Implement; `pnpm test`, `pnpm build`; commit `feat(playground): synchronised variant player`.

### Task 4: Score strip, lesson page, song view

**Files:** create `src/score/ScoreStrip.tsx`, `src/pages/{Lesson,Song,Home}.tsx`, `src/i18n.ts`, Playwright tests

- [ ] Lesson order: question, listen, answer a listening question, then the explanation appears, then "change it
  yourself", then a link to the song view. The explanation is not visible or in the accessibility tree before an answer
  or "skip".
- [ ] Changed notes and chords differ by shape as well as colour; the current chord is shown as text; keyboard: space
  plays, digits choose a variant, arrows seek a bar.
- [ ] Playwright on 1280 px and 360 px with the test song: complete one lesson, no horizontal scroll, and measured
  position error under 20 ms after a switch. Commit `feat(playground): lessons and song view`.

### Task 5: Real content

Waits for the new jazz song.
- [ ] Build `original`, `square`, `dominant-iv`, `dominant-i`; write the run record; export.
- [ ] Lessons `dominant.json` and `syncopation.json` in both languages with `from` claims; a test resolves every claim.
- [ ] A manual check guide, `docs/guides/theory-playground-manual-check.md`. Commit.
