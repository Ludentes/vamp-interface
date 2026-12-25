---
status: live
topic: music-generation
---

# A person leads, the tool helps: iterating on a song in the playground (2026-12-25)

Kirill: "We also need to provide the tools for human lead iteration process. I mean our playground needs it. What human composer iterates on, what
questions and answers, etc." Status: proposal, nothing built, nothing decided by Kirill.

## Why

- Rules and scores do not find the good tune: our melody score gives three famous tunes 0.87-0.91 and a quick exercise of ours 0.90
  (`exp_output/pipeline_runs/2026-12-25-known-tunes/results/notation.txt`). It notices broken notes (0.62-0.70), not greatness. The choice of hook and character stays with a person.
- Every big improvement so far came from Kirill saying in plain words what was wrong, and an agent changing one thing. That loop works, but only through chat.
- **AI Song Contest 2020** (13 teams, 61 people; saved copy): teams found the models hard to steer, made masses of samples and picked by hand. They worked in parts
  (words, tune, chords) and asked for tools that are split up, steerable and understandable.
- **Cococo** (CHI 2020, 21 novices; saved copy): working piece by piece with steering, against plain regeneration, raised the rating for expressing one's goals (5.5 against 3.8) and for
  ownership (5.2 against 3.8). People built bit by bit, listened, and found faults that way. Novices and four-part harmony, not songwriters and songs.

## The two studies, and what steering means

**Steerability:** how surely a request changes the thing you asked for, and nothing else. Two parts: does it obey, and does the rest stay.

**AI Song Contest 2020** (Huang and others, ISMIR). 13 teams, 61 people, each made a whole song with the tools of that year. What they did when the model would not obey:
- fed it an example with the wanted property (a rising line to get a rising line);
- retrained it on a small set in the wanted style;
- made masses of samples and picked;
- cut the song into parts with a model for each, then glued by hand. The small models knew nothing of the whole: nobody could ask for "a chorus that contrasts with this verse".
The authors note that motif, verse and chorus had no tool, and that fighting the tools broke the quick cycle of trying and choosing.

**Cococo** (Louie and others, CHI 2020). 21 people who had played an instrument but hardly composed. The same model twice: once with plain "fill this in", once with four controls: choose which voice, sliders sad-happy and
usual-surprising, "more like this / less like this", several versions to choose from. Ratings out of 7, controls against plain:

| | Controls | Plain |
|---|---|---|
| I can control it | 5.9 | 3.5 |
| I can express my goal | 5.5 | 3.8 |
| I feel able | 5.9 | 3.7 |
| It is my music | 5.2 | 3.8 |
| Effort | 4.1 | 4.8, no proven difference |
| Unique result | 5.1 | 5.0, no difference |

What to take from it:
- Building one voice at a time let them find the cause of a fault later. When everything changed at once they could not.
- People used the surprise slider hoping for faster or denser music, because no control for that existed. **Name controls after what is heard.**
- When the result was bad, some blamed themselves. The tool must say when the fault is its own.
- Having choices gave a feeling of ownership even when they were not used.
- It measured how people felt, not whether the music was better. We must test that ourselves.

**Our own levels of steering:**

| Means | How surely it obeys | Evidence |
|---|---|---|
| Seed | not at all, a lottery | takes differ by seed |
| Description | weak: moves sound and genre, not details | asked for swing it played straight (0.98-1.07); genre judged right in about half |
| Sung guide | strong for tune, words, timing | 82-88 % of notes right; swing copied (1.17) |
| Score | exact | it is what we write |

So a wish should be served at the lowest level that can do it exactly: score first, guide next, description last, seed only for choosing.

## The loop

1. **Hear** a short piece (4-8 bars), not the whole song.
2. **Point** at the place: tap the bar, line, word or note.
3. **Say** what is wrong or wanted, in plain words or from a short list.
4. **The tool asks at most one question,** only if the answer changes what it does.
5. **It offers two or three versions,** each changing one thing, each with one line: what changed and what it may cost.
6. **Compare** in sync, switch while playing; the old version is always one of the choices.
7. **Keep, undo or mix** ("words from B, tune from A"). **Lock** what is good, so later steps cannot touch it.

The person decides, the tool never silently "fixes". A broken rule is a remark ("this stress falls on a weak beat"), not a ban: a person may break it on purpose.

## What a composer iterates on, and the questions

The order is from cheap to late. A change high in the table undoes work below it, so settle it first.

| Layer | Questions the person answers | What they change | The tool can answer | Today |
|---|---|---|---|---|
| Idea | Who is it for? What should they feel? What one thing should they remember? | the brief | - | chat |
| Hook | Can you hum it after one listen? Is the name in it? | 2-bar figure: rhythm, shape, words | how often it returns, how it differs from the rest | missing |
| Form | Where does it lift? Is it too long? What returns? | sections, order, repeats | length, the highest note, note density per section | written by hand |
| Words | Would a person say this? Does it sing? | lines, single words | stresses, syllables, words that join badly | checks exist, no page |
| Rhythm of the words | Does it move or recite? Are vowels too long? | long and short, pushes, rests | long vowels, equal runs, stress against the beat | checks exist, no page |
| Tune | Where does it want to go? Where is the top? Does the end rest or ask? | contour, last note, a leap, sequence | stable or tense end, steps and leaps | checks exist, no page |
| Chords | Home or away? Brighter or darker? Too soon? | chord, when it changes | pull towards home, notes that clash | lessons change one chord, prepared ahead |
| Feel and band | Does the foot tap? Straight or swung? Who plays? | groove, density, bass, drums | swing, how full it is | program only |
| Contrast over the song | Does the chorus feel bigger? | range, density, who plays, loudness | curve per section | missing |
| Singing | Is every word clear? Does the voice tremble? | word, note length, voice settings | words a recogniser misses, pitch wobble | reports, no page |
| Sound | Which take gives goosebumps? | description, seed | lost words, gaps, wrong notes | ranking by command |

## Plain words to musical cause

A person says a symptom; the tool looks at likely causes. The first six are from Kirill's own remarks.

| "It ..." | Look first at |
|---|---|
| "is dragging" / "long vowels are not good" | note lengths and rhythm, then words |
| "sounds synthetic" | guide voice, vibrato on short notes, then the take |
| "says the word wrong" | pronunciation list, stress |
| "barks" | lone short notes and rests |
| "has gaps" | what the guide plays in the rests |
| "trembles" | one marked second: voice render or take |
| "is boring" | **ask:** same rhythm, no lift, or nothing to remember? |
| "does not end" | last note and last chord |
| "chorus does not lift" | range, note density, band |
| "I can't remember it" | hook: too long, no repeat, no contrast |
| "feels wrong here" | mark the place, offer the likely causes in turn |

Wish words (darker, brighter, slower, menacing): `2026-12-25-words-to-music-map.md`.

## Speed decides whether it is a tool

| Change | Hear it as | Time now |
|---|---|---|
| tune, chords, rhythm, form | plain voice tone and chords | about 2 s for a 30 s song (measured today) |
| words | sung voice of our score | minutes, one at a time; see the known-tunes run |
| sound, genre | finished recordings | some seconds per take, plus checks |

So most of the work must happen on the quick sketch. Sung voice and finished recording are for a version that is already liked.

## What must be kept

- Every version with its parent, what changed, who proposed it, the person's words, and keep / drop. This is a small tree, not a list of files.
- Locks per section and layer.
- Reasons for "drop" are the most useful data we can collect: they show which symptom had which cause.

## What exists and what is missing

- **Exists:** versions A/B/C in sync, the score view, "changes one thing" checks for a few edits (`playground/pipeline/variants.py`), all theory checks, quick sketch, voice build, takes, ranking.
- **Missing:** a server that runs edits; editing on the page; the version tree and locks; a step that proposes two or three musical alternatives; the plain-words table; checks shown as remarks at a place;
  song-level views (hook, lift, contrast).

## Two rooms, one house

- **Lessons** for visitors: guided, prepared, no way to get lost.
- **Workshop** for whoever makes a song: the loop above. Same player, score view and server. A lesson can end with a door to it.

They need the same small server as saved answers, so that server is the first brick for both.

## Smallest useful first version

One song section of 8 bars, the quick sketch only, one person (Kirill), Russian and English:
point at a line -> choose "boring", "drags", "does not end", "does not lift" or type words -> three versions -> compare -> keep, undo, lock.
An agent writes the alternatives, the checks filter broken ones. No drawing of notes by hand, no finished recordings.

**Test:** Kirill takes the quick exercise tune and improves it for 20 minutes. Then a blind comparison of first and last version, with the listening rule. If the last one does not win, the loop does not help and we stop there.

Afterwards, in this order: words and sung voice; feel and contrast; finished takes; colleagues.

## Open

- Who leads: someone who knows no notes (plain words first) or a musician (notes and chords first)? The proposal assumes the first, with note names available on request, as in the lessons.
- Agent cost and waiting time per round are not measured.
