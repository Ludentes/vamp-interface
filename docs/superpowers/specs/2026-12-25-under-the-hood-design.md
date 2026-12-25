---
title: "Under the hood" - the part of the music guide for people who like networks
status: current
version: 0.5
last_verified: 2026-12-25
owner: Kirill
area: music
audience: dev, pm
topic: music-generation
depends_on: docs/number-guide/README.md, docs/superpowers/specs/2026-12-23-theory-playground-design.md
---

# "Under the hood": design

## Changelog

| Date | What |
|---|---|
| 2026-12-25 | 0.5: the start page and page 1 are built; what differs from this design is in *As built* |
| 2026-12-25 | 0.4: Kirill chose the LLM enthusiast as the first reader; what follows from that (*The journey*) |
| 2026-12-25 | 0.3: proposal to attach the part to the song page instead of the lessons (*Where it attaches*); not decided |
| 2026-12-25 | 0.2: corrected after a builder check (report: `exp_output/pipeline_runs/2026-12-25-lesson-voices/reviews/under-the-hood-builder-check.md`): what exists, what each number means, page 5 waits, less to build for page 1 |
| 2026-12-25 | First version. A design only; nothing is built |

## What was asked

Kirill, 2026-12-25: "Also let's design the under the hood part based on the numbers guide." Earlier rulings that bind it:

- One guide for music, with an optional part called **"Under the hood"** / «Под капотом». It is never called a level or a depth. The music lessons are complete without it.
- For LLM enthusiasts with a computer science or maths background. Matrices, dot products and derivatives need no introduction. Machine-learning words and musical words do.
- Same songs, same player. Real numbers from our networks, down to the vectors.

**Classification (brainstorming rule):** architectural. It adds a new kind of page and a new data file to the playground.

## The idea in one paragraph

A visitor has just heard a word sung: «флешки». Under the hood they follow that word through the networks that made it. Every page starts with something to **hear**, asks what the visitor thinks, and then shows the **real numbers** behind it. The order is the same as in a lesson: listen, answer, look, change something, check yourself. The difference is what is looked at: vectors in place of chords.

## Three ways to do it

| | What | For | Against |
|---|---|---|---|
| A | Put the number guide online as text | almost no work | no sound, long; it was written for one reader, and the PDF already serves him |
| **B** | **Short pages, one question each, in the playground's own form, with one thing to move by hand** | same habits as the lessons; each page stands alone; can stop after the first | pages must be written again, not copied |
| C | One big live diagram of the whole chain | impressive | much work before the first useful minute; hard on a phone; the visitor does not know where to click |

**Chosen: B.** The map from C comes in as a small strip at the top of every page ("you are here"), as in the number guide.

## The pages

Every page is one question. The first is built and tried with people before the others.

| # | Question (en / ru) | What you hear | What you move by hand | The idea it teaches | In an LLM | Chapter |
|---|---|---|---|---|---|---|
| 1 | Where do the words live? / Где живут слова? | the song; the same with seven heads off; the same with seven other strong heads off | which of three groups of heads is off; a map of all 384 | attention heads have jobs, and a switch-off test needs a control of equal size | ablation studies of heads | generator |
| 2 | How does a head find a word? / Как «голова» находит слово? | the word in a loop | a moment of the song; the scores of the tokens; the result of softmax, live | query · key, softmax, a weighted sum | exactly the same formula | generator |
| 3 | How does noise become a song? / Как из шума получается песня? | the state and the network's guess after each of five steps | the step, 1 to 5 | flow matching; most is settled after one step | **different**: an LLM adds one token at a time, this one refines the whole song at once | generator |
| 4 | How much does it copy? / Сколько она списывает? | one seed with K = 0 to 5: more or less of the guide in the start | K, the number of skipped steps | the start decides what is kept and what is invented | a longer prompt leaves less freedom; only a comparison | generator, singer |
| 5 | Can a tune be a token? / Может ли мелодия быть токеном? | the guide, and the two notes of the word | six numbers, rounded to six digits, joined into one code | rounding, a vocabulary of 64,000, what it loses | a code *is* a token; ACE's planner writes them like text | codes |
| 6 | How does it read «флэ́шки»? / Как она читает «флэ́шки»? | our spelling; the plain spelling | letters and the stress mark; the pieces change | pieces are not syllables; neighbours change a vector | the same tokenizer as Qwen3 | words |
| 7 | How would it learn? / Как бы она училась? | nothing new | the learning rate, four sizes; promise against result | gradient, LoRA, why too big a step breaks it | the same LoRA | learning, generator |

Not included on purpose: the mix (it has no network), the judges and the latent as pages of their own. The latent is explained once, in a box on page 3, because it is needed there. The guide's text stays for those who want all of it.

### Page 1 in detail: "Where do the words live?"

1. **Hear.** Three versions, A, B, C, from the start of the song. Names hidden. Question: "What is missing in one of them?" Answers: the words / the tune / the rhythm / I hear no difference.
2. **Reveal.** A: normal. B: seven of 384 attention heads switched off. C: seven other heads switched off, chosen because they are at least as strong. In B the words are gone and the tune is not.
3. **Numbers.** Words heard by a recogniser: 94 % normally, 0 % in B, 90 % in C. Notes on the tune: 88 % in A and B; for C it is not measured yet in this song (blues 87 %, English 88 %). Eight takes each. A second row for the blues and the English jazz, where B still keeps 3 % and 14 % of the words.
4. **By hand.** A 24 × 16 map of the heads, coloured by how much of each head's attention lies on the word being sung. Tap a head to see what it looks at over the word. The seven are marked after the reveal, not before.
5. **What this shows, and what not.** The words come in through these seven; the tune comes another way. It does not show that the seven do *only* this. Nor does 0 % mean silence: with the seven off, the voice sings syllables or invented words, just not ours.
6. **Try yourself.** "Turn off seven random heads. Why is that a weak test?" Answer: ours first picked heads that did little, 3 to 6 times less than the seven. A control must be as big as the thing it controls.
7. **Back to the music.** Link to "Words and tune".

### The five other places where honesty needs care

- **Page 3.** Two sounds per step: the state (noisy) and the guess (the state minus the noise the network sees). The guess after step one is 0.935 like the end; takes of other seeds are only 0.63 to 0.64 like it. Both numbers belong on the page, since the first alone proves nothing.
- **Page 4.** Kirill has never compared our K = 3 with K = 2 by ear. The page asks for the visitor's opinion and does not say which is best.
- **Page 5.** ComfyUI and ACE's authors round differently, and Kirill's blind listening on that is still open. Our songs were made with ComfyUI's codes (42,662 for this word) and not the authors' (52,903), so showing only one of them would mislead. **The page is not built or shown until his answers are in.** Then it tells the whole story, mistake included.
- **Page 6.** Changing a word two places away can flip the vector of the stress mark (likeness −0.18). What that does to a song is not known, and the page says so.
- **Page 7.** Our numbers come from one song and one step. They fit the idea of LoRA and do not prove it. We have not trained anything.

## "What is shared with an LLM, and what is not"

A small table reached from every page, because this is the question such a visitor brings:

| Shared | Not shared |
|---|---|
| tokens, embeddings, attention, softmax, residual layers, LoRA | it does not write the next piece; it improves all 65 seconds together, five times |
| the caption passes through a language model, Qwen3 | the lyrics use only Qwen3's word table, then ACE's own encoder |
| ACE's song planner is a language model that writes music tokens | we keep the planner switched off; our composer writes the notes |

## Where it attaches (proposal, brainstorm of 2026-12-25, not decided)

Kirill: "Let's brainstorm the best way to integrate the under the hood." If accepted, this replaces *The way in and the way back* below.

**The problem with links from lessons.** The jazz lessons play our synthetic voice and band, made from the score. The numbers here belong to the network that made the finished recording, which those lessons never play. "How the network sings these words" after "Words and tune" would be untrue. Only three of eleven lessons had a page anyway.

**The song page already fits.** "How the song was made, step by step" ends with the finished recording, take `chiA_s6`. The number guide traces a close twin of it.

| | How | For | Against |
|---|---|---|---|
| **A. Along the song (recommended)** | steps made by a network link to their page | sound and numbers match; the order exists | fewer visitors reach the song page |
| B. A separate section | own entry and list | easy to find and to send | feels like a second site |
| C. A switch on every page | numbers added to the page you are on | feels like one guide | empty on most lessons, clutter for musicians |

A, with one direct link from the front page:

| Song step | Pages |
|---|---|
| Lyrics | 6 |
| Sung guide | 5 |
| Finished recording | 3, 4, 1, 2 |
| After the last step | 7 |

- The word «флешки» comes back at every step: letters, codes, sound. The song page is then the map, and no separate strip is needed.
- Steps without a network say so: "No network here: we chose these chords by rule."
- One lesson keeps a link: "What makes a genre?" plays network recordings, so it can lead to page 4.
- Page 1 is still built first.
- Weak point: the traces are Russian. English visitors go to the Russian recording, or the English take is traced too.

**Decided (Kirill, 2026-12-25): the LLM enthusiast comes first.** The pages work as one journey; the links from the song page come second.

## The journey

Follows from the decision; proposed, not yet approved in detail.

- **A start page at `#/hood`, built together with page 1.** This reader arrives by a direct link and has seen no lesson. The start page plays the finished recording, points at one word («флешки»), shows the path of the word as a small map, and has the table *What is shared with an LLM, and what is not*. This replaces the earlier rule "no list while there is one page". Pages not built yet are not shown.
- **The order stays 1 to 7:** first hear the effect, then look inside. 1 where the words live, 2 how one head finds a word, 3 noise to song, 4 how much is copied, 5 codes, 6 reading the letters, 7 learning. This is not the order in which the song is made; the map on the start page shows that one. Until page 5 may be shown, 4 leads to 6.
- **Each page ends with "Next".** The way back to music is a second, quieter link.
- **Musical words are explained where they appear,** since this reader skipped the lessons: guide, score, take, bar. Machine-learning words too, one line each. Matrices and dot products are not explained.
- **The front page** has one entry below the lessons.
- **Song page:** links from its steps come after page 3, when there is something to link to.

## The way in and the way back

- After a lesson's explanation, at most one quiet line: "Under the hood: how the network sings these words". Never before the lesson is finished, never on the front page above the lessons.
- The front page gets one entry below the lessons.
- Every page ends with a link back: to the lesson in the table, or to the song itself where no lesson fits (pages 2, 3 and 7).

| Lesson | Page |
|---|---|
| Words and tune | 1, 6 |
| What makes a genre? | 4 |
| Home note | 5 |
| All the others | none. The score sets major, swing and form; no network decides them. That is worth one sentence on page 4 |

## How it fits the playground

- **Address:** `#/hood/<id>`; list at `#/hood`.
- **Player:** the same engine and the same A/B/C keys. Recordings are finished songs without a separate voice track, which the "What makes a genre?" lesson needs too, so that change is made there, together with the lessons of 2026-12-25.
- **Not the lesson file format.** A lesson describes a score; a page here describes numbers. A second format keeps both simple.

| File | Holds | Made by |
|---|---|---|
| `public/hood/<id>.json` | texts in both languages, question, answers, claims, link back | written by hand |
| `public/hood/<id>.data.json` | the numbers shown | `pipeline/export_hood.py` from saved traces |
| `public/hood/<id>_*.m4a` | the sounds | the same script; not in git, as now |

- **Claims.** As in the lessons, every number in a sentence names the place in the data file it comes from, and a test compares them. The export itself refuses numbers that differ from the guide's saved ones, so the guide and the site cannot drift apart. The saved traces are not in git; the exported numbers are. A sentence that is not measured says so in words ("we think", "the authors say").
- **Moving parts:** each is a component that gets plain numbers and knows nothing about files. Page 1 needs only `HeadMap`. `SoftmaxByHand`, `StepSlider` and `RoundingByHand` come with their pages. While there is one page, there is no list at `#/hood` and no strip with the map.
- **Where the arithmetic runs.** Softmax and rounding are calculated in the browser on the real vectors, so the visitor may change them. Everything a network must answer is prepared in advance. The page says which of the two it is.
- **Size:** at most 200 kB of numbers a page, and 4 MB of sound: three whole songs are about 3.3 MB. The full query and key (128 numbers each) are shown for one word; the rest is shown as shares.
- **Phones and screen readers.** The head map is also a list ("layer 3, head 10: 76 % on the sung word"). Colour never carries the meaning alone.
- **Failure.** Sound missing: the page still shows the numbers and says so. Data missing: "this page could not be loaded", as for a lesson.

## What exists and what must be made

| Page | Exists | Missing |
|---|---|---|
| 1 | all three versions for all three songs; `heads.json`; the word tables | tune number of version C in the Russian jazz; equal loudness; the export |
| 2 | queries and keys of two heads (layer 2 head 4, layer 3 head 10) at the word; shares of all heads, five steps | the export; other heads only if the page needs them |
| 3 | state and velocity of all five steps in `trace.pt` | decode ten latents (seconds on the graphics card) |
| 4 | nothing usable: the K = 2 takes are of an older song over Awata's guide | one seed at K = 0 to 5, a few seconds each; checks |
| 5 | raw numbers, digits and code 21 | the export |
| 6 | the cuts and the likeness numbers | both spellings with one seed; Kirill's ear on whether the l is really different |
| 7 | the four learning rates | nothing but the export |

**Which voice.** The saved takes were sung over a guide by CHiAKi, so the same credit line applies. Takes made from Awata's guide are not used.

## Order of work

1. Page 1 with its export, the data tests and the link from "Words and tune". Try it with Kirill and two or three people who know LLMs.
2. If they reach the end and can say what the control was for: pages 2 and 3.
3. Then 4, and 5 after the rounding verdict.
4. 6 and 7 last. They have the least to hear.

**When to stop.** If the first visitors skip the numbers and only play the sounds, page 1 becomes an ordinary lesson and the rest stays a document.

## How we will know it works

- Without help, a visitor who knows LLMs can say after page 1 where the words enter and why version C was needed.
- Nobody has to open it to finish a music lesson.
- Tests: claims against data, data against the guide's traces, keyboard only, phone width, both languages, each moving part against numbers worked out by hand in the guide.

## Rulings made without asking

- **Ruling:** short pages, not the guide's text online. Because the lessons' form is already built and tried. If wrong: the text can still be published; nothing is lost.
- **Ruling:** page 1 first, and a stop after it. Because it has the clearest sound and needs no new material. If wrong: one page to redo.
- **Ruling:** page 5 waits for Kirill's blind listening and does not hide the difference afterwards. If wrong: it comes a little later than it could.
- **Ruling:** Russian and English from the start, with the Russian song as the example on both sides, since the saved traces are of the Russian take. The English page explains the word («флешки», "flash drives"). If wrong: traces of the English take must be made.

## As built (2026-12-25)

- **Files:** `playground/public/hood/`, `playground/src/hood/`, `src/pages/HoodStart.tsx`, `HoodWords.tsx`, `pipeline/export_hood.py`.
- **Numbers.** The tune was measured again with the repeatable pitch reader: 88 % in A, 87 % in B, 89 % in C (blues 87 / 84 / 87, English 88 / 88 / 87; a wrong tune 17 / 21 / 16). The numbers in *Page 1 in detail* are the older ones.
- **The first two lines** (16 seconds), not the whole song, going round.
- **The crosses on the map follow the version that plays.** That is the thing to move by hand, besides tapping a head.
- **Two shares for each head:** on the word while it is sung, and on the same word while other words are sung. Without the second, a dull head looks like a reader: 289 of 384 heads rest on a stress mark that happens to lie in our word.
- **After two reviews** (`exp_output/pipeline_runs/2026-12-25-under-the-hood/reviews/`): on a phone the chosen head's two shares stay at the bottom of the screen; a head can also be chosen by layer and number; the crosses work without the sound. The page now says that the demo has the words too, that C holds the strongest other heads *of the same layers*, and that the reading heads rest on the stress mark as well.
- **Known weak spot:** the title "Where do the words live?" hints at the answer to "What is missing in one of them?". Kept, because Kirill chose it; the reviewer's other title is "What did we switch off?".
- **Not built:** "Next" (there is no page 2), and sending the answer to the answer server.

## Open for Kirill

The try-out: himself, and two or three people who know LLMs. `docs/guides/playground-listeners-check.md`, *Under the hood*.
