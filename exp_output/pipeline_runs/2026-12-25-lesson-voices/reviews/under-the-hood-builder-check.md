# "Under the hood" design: builder's check (2026-12-25)

Checked: `docs/superpowers/specs/2026-12-25-under-the-hood-design.md` against `docs/number-guide/`, `exp_output/number_guide/`, `playground/` (working tree, which has uncommitted changes from another session). No GPU job, no music build. One CPU probe beside this file.

## The most important points

- **The lessons the pages link to are not there.** `playground/public/lessons/index.json` has `home`, `dominant`, `syncopation`. "Words and tune" and "What makes a genre?" do not exist (both are only ideas: `docs/music-backlog.md:479-480`, `:526`, `:546`). So step 1 of *Order of work* ("the link from Words and tune") cannot be done. "Home note" exists as `home`.
- **"Every page ends with a link to one lesson" cannot be met.** The table gives a lesson only to pages 1, 4, 5, 6, and three of those four targets' lessons are missing. Pages 2, 3, 7 have none.
- **Page 1 needs more than "the export".** The "notes on the tune" number for the control was never computed for the Russian jazz.
- **Page 4's "takes with K = 2 and 3" are from another song with Awata's guide**, which the spec says is not used.
- **Page 5 as ruled shows a code that did not make any sound we have** (authors' rounding shown, ComfyUI's used).

## Statements and numbers the repo contradicts or does not support

Line numbers are for the spec unless a file is named.

| Spec says | What the repo shows | Verdict |
|---|---|---|
| Page 1: "Notes on the tune: 88 %, 88 %, and C's own number" | `exp_output/number_guide/heads_off/results/tune.json` has `base` 0.880, `read7` 0.881, `randA` 0.893. **No `strong7`.** `docs/number-guide/generator.md:225-229` also gives only normal and seven-off. Blues control 0.865 (`heads_off_blues/results/tune.json`), English 0.876 (`heads_off_en/results/tune.json`). See *The missing number* below | does not exist |
| Table: page 1, missing "nothing but the export" | Missing: that number; compressed and equally loud audio (only `.flac`, git-ignored, `exp_output/number_guide/.gitignore`); the export script; a per-head view "what it looks at over the word" must be cut from `trace.pt` | contradicted |
| Table: "all three versions for Russian jazz; two for blues and English" | `heads_off_blues/audio/` and `heads_off_en/audio/` each hold `base`, `read7`, `strong7`, 8 seeds each: **three** versions. Two is only what was copied to `listen_2026-12-24_heads_off/` | contradicted |
| "The recogniser's zero is helped by its own filter" | The filter belongs to the second recogniser (Whisper): `findings.md`, *Seven heads read the lyrics*; `reviews/adversarial-notes.md`. The 94 / 0 / 90 shown are the main one (GigaAM), which did write words for some takes and still scored 0. So the zero shown is not the filter's doing | contradicted |
| Page 4: "takes with K = 2 and 3" exist | For `chiA_s6`'s song every saved take in `2026-12-23-jazz/takes/` has `noise_start: 3`. The K = 2 against 3 takes are `exp_output/ace_k3_production/takes/`, older lyrics, **Awata** guides (`docs/research/2026-12-21-ace-k3-production.md`). That contradicts "Older takes made from Awata's guide are not used" | contradicted |
| Page 4: "at five different moments" against "one seed at K = 0 to 5" | K = 0..5 is six values | contradicts itself |
| Page 4: "a few seconds each; checks" | Which checks is not said. Render time is supported (about 1 s a take, `findings.md`) | unclear |
| Page 5: "the guide, and the two notes of the word" with "six numbers ... one code" | One code is 200 ms. Code 21 (4.20-4.40 s) covers only the first note's vowel; the word is codes 19-26 (`codes.md`, `README.md` *six clocks*) | partly unsupported |
| Page 5: "shows the authors' rounding only and does not mention the difference" | All our sounds were made with ComfyUI's rounding (`codes.md`, *The mistake we found*): code 21 was 42,662 (42,752 in 16-bit, `chiA_s6/codes.json` `index_16bit`), not 52,903. Showing 52,903 as this song's code would be false | contradicts the repo |
| "A second test compares the data with the number guide's own saved numbers" + "Moving parts ... against numbers worked out by hand in the guide" | Hand examples exist for softmax (`generator.md`) and rounding (`codes.md`). None for `HeadMap` or `StepSlider` | partly unsupported |
| Recordings without a voice track: "that change is already made there" | Made in the working tree only, **not committed** (`playground/src/types.ts:41`, `player/engine.ts`, `song/parseSong.ts`, `git status`). No "What makes a genre?" lesson exists | partly supported |
| Size: "at most ... 3 MB of sound a page" with page 1's three versions "from the start of the song" | Our AAC is 128 kbit/s; `public/songs/umka-jazz/steps/recording.m4a` is 1,086,973 bytes for 65.6 s. Three full versions = 3.26 MB, before the blues (101 s) and English rows | contradicts itself |
| "200 kB of numbers" with "tap a head to see what it looks at over the word" for 384 heads | Full data is 384 heads x 19 moments x 356 tokens = 2.6 million numbers (`trace.pt` `steps[0].xattn`). Fits only if cut to a few tokens a head; the cut is not said | unsupported as written |
| "Which voice. The saved takes were sung over a guide by CHiAKi" | True for the heads-off takes of all three songs (`takes/*.json`, guide `*_chiA_*`) and for `chiA_s6`. Not true for the K = 2 takes above | mostly supported |

Is every item of *What exists and what must be made* there?

| Page | Really there | Not there or not as said |
|---|---|---|
| 1 | audio (flac, on this disk only) for 3 songs x 3 versions; `chiA_s6/heads.json` (384 heads, average share on the sung word); `head_out_norm`; `results/table.md`; harness files | C's tune number for Russian; "two for blues and English" is wrong |
| 2 | `trace.pt` holds q, k, values, w, out for **only two heads**, (2,4) and (3,10), 19 sound tokens (49-67), 356 word tokens, all 5 steps | nothing else missing for head 3.10; no other head can be done by hand |
| 3 | `steps[i].x`, `.v` (1640 x 64, float32), `final_latent` | decoding (needs the graphics card), as said |
| 4 | nothing usable for this song except K = 3 | K = 2 too must be rendered |
| 5 | `chiA_s6/codes.json`: raw, soft, clip, digits, index for both roundings | ok |
| 6 | `chiA_s6/words.json` (tokens, some cuts in `wrong_e`); the likeness changes are in `reviews/path/maths-b/probe_lyrics.out`, `probe_more.out`, not in `words.json` | renders, as said |
| 7 | `chiA_s6/backward.json` `sgd_on_B` (rates 1, 10, 100, 1000, also 0.0001) | ok |

Checked and supported: 384 heads, seven of them; 94 / 0 / 90 %; 3 % and 14 %; eight takes; control "at least as strong" (after the output matrix 120.6 against 81.7, `reviews/adversarial-notes.md`); "3 to 6 times less" (81.7 against 27.7 and 13.5); 0.935 and 0.63-0.64; likeness -0.18; 64,000 codes; planner off; lyrics use only Qwen3's table.

All inputs of the export (`*.pt`, audio, `music_eval` separation cache) are git-ignored. A fresh clone cannot run `export_hood.py`; the spec should say the exported `.data.json` is committed.

Two more, smaller:

| Spec says | What the repo shows |
|---|---|
| Each claim carries `measured`, `source` or `inferred` | `claims.md` also uses `code`, `guess`, `open`, `refuted`. The spec gives no mapping |
| Page 1: "A: normal" | A is the lab's `base` take (`cover_lab.py`), not the recording the visitor heard in a lesson. `docs/music-backlog.md:544`: these lab scripts feed mono guides in quieter than ComfyUI does. The three versions compare fairly with each other; do not call A "the song you heard" |

## Questions a builder would have to guess at

### Answered by the repo

| Question | Answer | Where |
|---|---|---|
| Which take is the example? | `chiA_s6`; word «флешки» at 4.11 s, window 3.97-5.30 s, sound tokens 49-67, frame 108, code 21 | `docs/number-guide/README.md`, `chiA_s6/check.json` |
| Which heads are off in B and C? | B: 2.6 3.10 3.11 4.3 5.8 5.9 6.8. C: 5.1 5.4 3.13 6.0 6.12 6.1 5.5 (layer.head from 0) | `heads_off/results/arms.json` |
| Which seeds sound good to use? | Already chosen for listening: Russian 6, English 6, blues 4 | `listen_2026-12-24_heads_off/README.md` |
| What colours the map? | `heads.json` field `on` (average over 64 words, first step we run). Layer 3 head 10 = 0.757 | `scripts/number_guide/attention_heads.py` |
| Step times | 0.833, 0.75, 0.643, 0.5, 0.3 | `generator.md`, `check.json` |
| Credit line | `Vocal: ...` entries exist; finished recordings use "Guide Vocal: CHiAKi (DiffSinger)" and ACE-Step 1.5 (MIT) | `playground/src/content/credits.ts` |
| Audio format | AAC 128 kbit/s stereo, git-ignored | `playground/pipeline/export.py:65` |
| Words for the pages | EN/RU terms and words to avoid | `docs/guides/playground-glossary.md` |
| New renders (pages 3, 4, 6) | Settings from the recipe; jitter off | `docs/guides/ace-cover-production-recipe.md`, `findings.md` |

### Minor: a sensible choice

| Question | Choice |
|---|---|
| How does the engine play a page that is not a song? It needs `bpm`, `length_q`, `variants[].stems.band` (`engine.ts`, `types.ts`) | Build a small `Song` in memory with `bpm: 60`, so one quarter is one second |
| Routing: `App.tsx` matches only `lesson` and `song` | Add `hood` |
| How long are page 1's versions? | The first 20 s (contains the word), loudness matched as `make_choose.py` does. Solves the 3 MB limit |
| Audio for the blues and English rows? | No, numbers only |
| A, B, C order fixed or shuffled? | Fixed, as ruled (A normal); names hidden until an answer |
| What does "tap a head" show? | 19 moments of the word, the 5 strongest word tokens and "all others" |
| Is page 1's answer sent to the answer server? | Not in the first version |
| When is a lesson "finished" for the quiet line? | When its explanation is shown (answered or skipped) |
| Which quiz on pages 2-7? | None until the page's text is written |
| Page 2: what may the visitor change? | The moment, the step, and the five largest scores; shares recompute |
| Page 3: which seconds are decoded? | 2-10 s, both state and guess, 5 steps |
| Page 4: what are the "checks"? | Words heard and notes right, on the one take shown |
| Page 6: which is the "plain spelling", which others? | «флешки»; offer the four rows of the table in `words.md`, prepared (no tokenizer in the browser) |
| `#/hood` list and the strip "you are here" | A plain list; the strip a row of text boxes |
| Is `.data.json` in git? | Yes; only audio stays out |
| Who passes the trial of step 1? | Two of three testers say what the control was for; Kirill watches, since nothing records skipping |

### Only the owner can decide

Ask one at a time, the first first.

1. **Where does page 1 hang, as "Words and tune" does not exist?** Suggested: the front-page entry only, with the back link to the front page; add the lesson link when that lesson is built.
2. **Page 5: may it show a code that is not the one our songs used, without saying so?** Suggested: no. Either wait for the rounding verdict (the set in `listen_2026-12-25_rounding/` waits) or say in one sentence that our program rounds differently.
3. **May page 1 be built now** (the spec's own open question). Note that the number guide it rests on still waits for Kirill to read it (`RESUME.md`, *Next steps*).

Not needed to build: anything going online needs Kirill's word anyway (`docs/music-backlog.md`, *One guide*).

## More than the goal needs

The goal of the first slice is: a visitor says where the words enter and why the control was needed.

- **The second test against "the guide's own saved numbers".** Let `export_hood.py` read those very files (`table.md` sources, `tune.json`, `heads.json`); the claims test then covers it.
- **A per-head drill-down for all 384 heads.** The map plus the seven and the seven controls teaches the point; it also keeps the data far under 200 kB.
- **A `measured / source / inferred` mark on every sentence.** Mark only what is not measured.
- **`#/hood` list, "you are here" strip, shared-or-not table on every page** while there is one page. The table can be one box on page 1; the rest can wait for page 2.
- **A common format and four components for seven pages** before page 1 has been tried. Build `HeadMap` and only what page 1 reads.

## The missing number

`probe_tune_strong7.py` (beside this file) repeats `tune_check.py`'s "notes right" for the Russian jazz control, CPU only, from the saved separated vocals; it writes nothing into the run folders. Result: see below.

**Result: the number does not exist in the repo, and I did not finish computing it.** The computer was heavily loaded (load 25-29), one take needed about 6 minutes of CPU time on the clock, so I stopped my probe after the first take: control, seed 1, 0.785 (`probe_tune_strong7.out`). One take is **not** the number to put on the page, and no `base` take was recomputed to compare with. To finish: run `tune_check.py`'s method for `strong7` (the script rewrites `results/tune.json`, so give it all arms: `base read7 randA strong7`).

What the saved harness files do show (a different measure, share of note frames within 50 cents, median of 8, `heads_off/results/harness/*.json`): `base` 0.581, `strong7` 0.594, `read7` 0.603. So the control very likely keeps the tune, but the spec's "notes on the tune" cannot be filled in yet.
