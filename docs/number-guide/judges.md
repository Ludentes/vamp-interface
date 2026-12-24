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

*In an LLM:* Whisper has a language model inside, and it bends unclear sound towards likely words. GigaAM has the same habit, only much weaker. So a good score can flatter us, and strange words like product names suffer. That is why two recognisers judge every Russian take. English takes have only one.

## Are the notes right?

A network (CREPE) reads the pitch 100 times a second. Within our word:

| Note | Middle pitch | Frames within half a semitone |
|---|---|---|
| G4, 67 | 67.00 | 95 % |
| F#4, 66 | 65.87 | 78 % |

Two numbers for the whole song:

- **Notes right:** 88 % of the notes are sung within half a semitone (middle value of 8 takes; scoring the same files again gave 89 %).
- **Kappa:** agreement beyond luck. The voice agrees with the tune in 65.7 % of the frames of the notes, after the best stretching of time (up to 16 s) and in the best key. All this freedom helps a wrong tune too. A shuffled tune would get 45.3 %. So kappa = (0.657 − 0.453) / (1 − 0.453) = **0.37**.

**By hand:** 100 % agreement gives kappa 1. As good as luck gives 0.

**The ruler trembles.** We measured the same file five times and got 0.33, 0.37, 0.37, 0.38, 0.38. The pitch program adds a little random noise on purpose, up to 0.2 semitones, to hide its coarse steps. So a difference of 0.04 between two takes means nothing. Medians of eight takes are safer.

Our gate asks for 0.50, and our good songs reach 0.30 to 0.48. So **the gate is wrong or too strict for this music**. One reason: a frame without pitch counts as a miss, and consonants and gaps have no pitch. A reviewer tested it with made-up voices: a *perfect* singer who is silent for 18 % of each note, as in this take, gets only 0.72. Slides into the notes cost about as much. Being 80 ms late costs nothing. We found this while writing the parameter book; it still needs a decision.

## Does it sing on time?

We compared the moment of every recognised letter in the cover with the same letter in the guide voice, about 290 letters per take, 8 takes. The recogniser's delay is the same on both sides, so it cancels.

**Median: 0.03 s early**, less than one step of the recogniser. Eight letters of ten lie between about 0.1 s early and 0.04 s late. The covers sing on time. So the late reading head in the [generator chapter](generator.md) is not a late singer.

## Buzz, ringing, clicks

- **Metallic buzz.** Between 4 and 8 kHz a natural voice is partly noise. In a buzzing one the harmonics stand out. At 4.32 s the harmonics of 398 Hz stand at +1.7 dB, the space between them at −11.1 dB: a gap of 12.8 dB in this one frame. The middle over the whole song is 7.6. The limit is 8.
- **Ringing:** the highest peak of the average spectrum above its surroundings. Here 6.9 dB, limit 12.
- **Clicks:** predict each sample from the 24 before it. Where the prediction fails 30 times worse than usual, there is a click. Here one, at 41.8 s. Limit 3.

## Taste

SongEval listens to the whole song and gives five marks from 1 to 5. It learned from 2,399 songs rated by 16 trained musicians *(source)*. Ours: 4.12 on average (coherence 4.20, musicality 4.11, memorability 4.25, clarity 4.01, naturalness 4.04).

We use it to spot damage, not to choose the best song. Two settings of one guide differed by 0.02 to 0.06, two guide singers by up to 0.39. Kirill's ear decides.

Its page allows non-commercial use only, so it stays optional in anything we publish.

## The way back

No judge teaches ACE. We only keep or drop takes. This is **best of N**: in one test, on songs made from text alone, ACE's own word score picked 1 take of 8. Whisper found 92 % of its words, against 84 % in the average take. Three other songs gained more. It is learning without a gradient. The [next chapter](learning.md) compares the two.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Do not count consonants as wrong notes | a perfect singer should get a perfect score | small; raises the version of the test bench | found by the review |
| Remove the random noise from the pitch measurement | same file, same score | small; raises the version of the test bench | found today ([findings](findings.md)) |
| Fix the melody gate | our good songs fail it | small: set it from songs Kirill likes | open |
| Lost-word alarm from the seven reading heads | cheaper than a recogniser; knows *where* | medium | idea; compare a word with itself across takes |
| Measure the hard е directly | the recogniser is deaf to it | small | done once by hand |
| Judge the first guess, not the finished take | most of a take is settled after one step | medium | idea |

## Sources

- GigaAM v4, the version we run: `gigaam-v4-readme` in `docs/research/sources/2026-12-24-number-guide/`. (The paper arXiv 2506.01192 describes the older v2.) Whisper: arXiv 2212.04356.
- CREPE: arXiv 1802.06182, run through `torchcrepe`, which adds the noise. SongEval: arXiv 2505.10793; its README says CC BY-NC-SA, its LICENSE file Apache 2.0, so we follow the stricter one.
- Best of 8: `docs/research/2026-12-20-ace-lyric-coverage.md`. Test bench: `scripts/music_eval/`. Made-up voices: `exp_output/number_guide/reviews/path/maths-b/probe_kappa.py`.

Next: [learning](learning.md).
