# The judges: is it a good take?

One guide gives as many takes as you like, one per seed. Somebody has to choose. Before Kirill listens, programs measure every take: are the words there, are the notes right, does it click or buzz?

**Where the numbers come from.** Take 6 of the Russian jazz made without jitter (`base_s6`, the twin of the take in the other chapters), and our own test bench, version 1.4.

**How sure we are.** The measurements are exact. Whether a limit is in the right place is a different matter; some come from one verdict by ear, and we say so.

## Words you need

- **Separation:** a network splits the song into voice and band. All word and note tests use the voice alone.
- **Recogniser (ASR):** speech to text. For Russian we use GigaAM, with Whisper as a second opinion; for English only Whisper.
- **Recall:** the share of our words that the recogniser found.
- **Gate:** a limit. Failing it marks the take.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] --> E["Sound to latent"] --> C["Codes"] --> D["Generator"] --> A["Latent to sound"] -->|"stereo song"| J[["THE JUDGES"]]
  W["Words and caption"] --> D
  S -.->|"notes to compare"| J
  W -.->|"words to compare"| J
  style J fill:#ffd54f,stroke:#333,stroke-width:3px
```

```mermaid
flowchart LR
  X["song"] --> Y["voice"] --> A["words?"]
  Y --> B["notes?"]
  Y --> C["buzz, ringing?"]
  X --> K["clicks?"]
  X --> T["taste"]
```

| | Shape | Clock |
|---|---|---|
| **In** | stereo song, 48,000 samples a second | the song's clock |
| **Out** | about a dozen scores; a few of them have limits | one per song |

## Are the words there?

GigaAM (235 million numbers) writes one symbol every 40 ms, from a list of 60 signs (letters, space, apostrophe), or a **blank**: "nothing new". The raw output around our word:

`_бррос_ь_те______  _фф_ле__ш_кки____`

To read it: melt repeated symbols into one, then drop the blanks. фф → ф, _ л е _ ш _ кк и → **флешки**.

| Time | 4.35 | 4.39 | 4.47 | 4.51 | 4.63 | 4.71 | 4.75 | 4.79 |
|---|---|---|---|---|---|---|---|---|
| Symbol | ф | ф | л | е | ш | к | к | и |
| Chance | 1.00 | 0.98 | 1.00 | 0.99 | 1.00 | 1.00 | 0.68 | 1.00 |

![The sung pitch and the recogniser's letters](img/judges-word.png)

*What to notice, top: the voice sits on our notes, except for the scoop and the start of «ки», which comes from below. Bottom: «ф» is written at 4.35 s, but the guide sings it from 3.98 s. «и» comes at 4.79 s, about when its vowel starts. So do not read the time of a letter as the time of its sound.*

**Does it hear the hard or the soft е?** We asked for the loss of four texts, that is −ln(chance), on a clip of 3.6 seconds that holds the first line:

| Text | Loss |
|---|---|
| бросьте пульты бросьте флешки | 0.11 |
| … флэшки | 4.28 |
| … фишки | 23.59 |
| … (word missing) | 74.81 |

It strongly prefers the usual spelling. It cannot tell us whether ACE sang «флешки» or «флэшки», probably because it learned that people *write* флешки *(inferred)*. For pronunciation we measure the vowel itself.

**Recall for the whole song: 0.955.** We count how many of our words the recogniser wrote exactly, in any order. A near miss counts as lost.

*By hand:* we wrote «бросьте пульты бросьте флешки», it heard «бросьте пульты бросьте фишки». Three of four words: recall 0.75.

Skipped lines are found in another way: there we compare in order, and similar words count partly. A line counts as skipped if less than about a third of it was found.

**Lost words are mostly the same words in every take.** In 8 takes of each song:

| Song | Lost in most takes | Share of all losses from words lost in 4 or more takes |
|---|---|---|
| Russian jazz | «будит» 7, «экраны» 6, «Умка» 5, «гостю» 5 | 62 % |
| Russian blues | «музее» 8, «киоск» 8, «и» 8, «а» 7, «за» 6 | 78 % |
| English jazz | "Umka's" 8, "'em" 8, "ten", "at" and "Umka" 7 | 61 % |

New seeds rarely save such a word; a new line may. And some are not lost at all: «будит» is only *written* «будет». So 94 % is close to the best this ruler can show.

*In an LLM:* Whisper has a language model inside, and it bends unclear sound towards likely words. GigaAM has the same habit, only much weaker. So a good score can flatter us, and strange words like product names suffer. That is why two recognisers judge every Russian take. English takes have only one.

## Are the notes right?

A network (CREPE) reads the pitch 100 times a second. Within our word:

| Note | Middle pitch | Frames within half a semitone |
|---|---|---|
| G4, 67 | 67.00 | 95 % |
| F#4, 66 | 65.87 | 78 % |

Two numbers for the whole song:

- **Notes right:** the middle pitch of the note is within half a semitone. In 8 takes with these settings the median is 88 % of the readable notes. A shuffled tune gets about 20 %.
- **Kappa:** agreement beyond luck, frame by frame. The voice agrees with the tune in 65.7 % of the frames of the notes, after the best stretching of time (up to 16 s) and in the best key. All this freedom helps a wrong tune too. A shuffled tune would get 45.3 %. So kappa = (0.657 − 0.453) / (1 − 0.453) = **0.37**.

**By hand:** 100 % agreement gives kappa 1. As good as luck gives 0.

**The ruler trembled.** We measured the kappa of one file five times and got 0.33, 0.37, 0.37, 0.38, 0.38. The pitch program adds a little random noise on purpose, up to 0.2 semitones, to hide its coarse steps. Since version 1.5 our test bench switches it off: same file, same number.

**The gate changed too.** It asked for a kappa of 0.50, and songs Kirill had accepted failed it. Kappa counts every frame, and consonants and slides have no right pitch. A made-up voice with every note right, but silent for 18 % of each note and sliding in from 1.5 semitones below, gets only 0.46.

Now the gate asks for **at least 75 % of the notes right**. We wrote this limit and four conditions down before we looked:

| Condition | Result |
|---|---|
| Same file, same number | yes |
| The four takes Kirill accepted pass | 81 to 98 % |
| Wrong tunes fail | 34 % at most |
| 30 % of the notes damaged: at least 9 of 10 takes fail | 51 of 51 |

*What it cannot do:* it finds a wrong tune, not a loose one. Covers made without the guide in the start mostly pass, with 77 % in the middle. A second, provisional check wants 75 % of the notes to be readable at all: otherwise three right notes and then silence would pass. ([The test](../research/2026-12-24-measure-repair.md))

## Does it sing on time?

We compared the moment of every recognised letter in the cover with the same letter in the guide voice, about 290 letters per take, 8 takes. The recogniser's delay is the same on both sides, so it cancels.

**Median: 0.03 s early**, less than one step of the recogniser; 0.018 s of it is ComfyUI's cut at the start. Eight letters of ten lie between about 0.1 s early and 0.04 s late. So the covers sing as much on time as the *guide*. Against the written *score* only 70 % of the note starts are on time, and most of that looseness is already in the guide. So the late reading head in the [generator chapter](generator.md) is not a late singer.

## Buzz, ringing, clicks

- **"Metallic buzz": high harmonics over noise.** Between 4 and 8 kHz a natural voice is partly noise. In a synthetic one the harmonics stand out. At 4.32 s the harmonics of 398 Hz stand at +1.7 dB, the space between them at −11.1 dB: a gap of 12.8 dB in this one frame. The middle over the whole song is 7.6. The limit is 8, and it is provisional: it separates our synthetic singer from ACE's voices. **Do not trust it alone.** On damaged test sounds added noise pushed it up, a truly metallic damage pushed it *down*, and vibrato blinds it. A high value may mean buzz, a clearer voice or a more synthetic one.
- **Ringing:** the highest peak of the average spectrum above its surroundings. Here 6.9 dB, limit 12.
- **Clicks:** predict each sample from the 24 before it. Where the prediction fails 30 times worse than usual, there is a click. Here one, at 41.8 s. Limit 3.

## Taste

SongEval listens to the whole song and gives five marks from 1 to 5. It learned from 2,399 songs rated by 16 trained musicians *(source)*. Ours: 4.12 on average (coherence 4.20, musicality 4.11, memorability 4.25, clarity 4.01, naturalness 4.04).

We use it to spot damage, not to choose the best song: on 8 songs its marks tended to run *against* Kirill's taste (too few songs to be sure), and extra reverb raised them. Two settings of one guide differed by 0.02 to 0.06, two guide singers by up to 0.39. Kirill's ear decides.

Its page allows non-commercial use only, so it stays optional in anything we publish.

## The way back

No judge teaches ACE. We only keep or drop takes. This is **best of N**: in one test, on songs made from text alone, ACE's own word score picked 1 take of 8. Whisper found 92 % of its words, against 84 % in the average take. Three other songs gained more. It is learning without a gradient. The [next chapter](learning.md) compares the two.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| A gate on notes instead of frames | does not punish consonants and slides | small | done, version 1.5 of the test bench |
| List words that are only spelled differently, and check them once by ear | the ruler counts them as lost: «будит», written «будет», in 13 of 16 takes | small | done; the ear is still to come |
| Remove the random noise from the pitch measurement | same file, same score | small | done |
| Lost-word alarm from the seven reading heads | could catch a skipped line | medium | weak for single words: with a carved band ACE's own word score was as high as with the voice alone (0.90, 0.89), but the words were not (65, 82 %) |
| Measure the hard е directly | the recogniser is deaf to it | small | done once by hand |
| Judge the first guess, not the finished take | most of a take is settled after one step | medium | idea |

## Sources

- GigaAM v4, the version we run: `gigaam-v4-readme` in `docs/research/sources/2026-12-24-number-guide/`. (The paper arXiv 2506.01192 describes the older v2.) Whisper: arXiv 2212.04356.
- CREPE: arXiv 1802.06182, run through `torchcrepe`, which adds the noise (we switch it off). SongEval: arXiv 2505.10793; its README says CC BY-NC-SA, its LICENSE file Apache 2.0, so we follow the stricter one.
- Best of 8: `docs/research/2026-12-20-ace-lyric-coverage.md`. Test bench: `scripts/music_eval/`. Made-up voices: `exp_output/number_guide/reviews/path/maths-b/probe_kappa.py`.

Next: [learning](learning.md).
