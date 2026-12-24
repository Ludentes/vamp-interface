# The score: a word becomes six numbers

First chapter of the path. Here no network works yet. We write a note down, move it to the right key, push it into swing, and turn beats into seconds.

**Where the numbers come from.** Our Russian jazz, `jazz_ru_v6_chiA`: 132 beats a minute, 4/4, E minor, 122 sung notes. The word is «флешки» in the first line, «бросьте пульты, бросьте флешки».

**How sure we are.** This chapter is arithmetic, checked against the project file the singer reads. Tests are marked as such.

## Words you need

- **Beat:** the steady pulse. **Eighth:** half a beat. **Bar:** four beats here. **bpm:** beats per minute.
- **MIDI number:** pitch as a whole number. 60 is middle C, 67 is G4, and +1 is one **semitone**, the next key on the piano. The 4 in G4 is the octave.
- **Syllable:** each sung note carries one. «флешки» has two: «флеш» and «ки».
- **Off-beat:** the second eighth of a beat, the "and" in "one-and-two-and".

## You are here

```mermaid
flowchart LR
  S[["THE SCORE"]] -->|"122 notes"| G["Guide singer"] --> M["Mix"] --> E["Sound to latent"] --> C["Codes"] --> D["Generator"] --> A["Latent to sound"] --> J["Judges"]
  W["Words and caption"] --> D
  S -.->|"the same lyrics"| W
  style S fill:#ffd54f,stroke:#333,stroke-width:3px
```

| In | What it is |
|---|---|
| draft | notes as letters and eighths: `флеш:Bb4:3 ки:A4:2` |
| tempo, key, swing | 132 bpm, down 3 semitones, swing on |

**Out:** a list of notes. Each has a start, a length, a pitch and a syllable.

## One note, step by step

```mermaid
flowchart LR
  A["Bb4, 3 eighths<br/>starts at eighth 10"] -->|"÷ 2"| B["beat 5"] -->|"+ 8 beats of intro"| C["beat 13"] -->|"swing"| D["13, on the beat: stays"] -->|"+ 20 ms"| E["beat 13.044"] -->|"× 60 / 132"| F["5.929 s"]
```

**When.** Before «флеш» the line has 10 eighths. So:

1. 10 / 2 = beat 5 of the line. The song has two bars of intro: 5 + 8 = **13**.
2. Swing moves only off-beats. Beat 13 is on the beat, so it stays.
3. A jazz singer sits a little behind the band. We add 20 ms: 0.020 · 132 / 60 = 0.044 beats. Now **13.044**.
4. One beat lasts 60 / 132 = 0.4545 s. So 13.044 · 0.4545 = **5.929 s**.

The guide starts one bar later than the build, at 4 · 0.4545 = 1.818 s. On the clock of the guide and the cover: 5.929 − 1.818 = **4.111 s**. All chapters use this clock.

**How high.** The draft says Bb4, MIDI 70. We move the song down 3 semitones, because the voice sits better there: 70 − 3 = 67, G4. The number of vibrations per second:

$$f = 440\cdot2^{(p-69)/12}$$

For 67: 440 · 2^(−2/12) = **392.0 Hz**. For «ки», 66: 440 · 2^(−3/12) = **370.0 Hz**.

*By hand:* twelve semitones double the frequency. So one semitone multiplies by 2^(1/12) = 1.0595, and 370.0 · 1.0595 = 392.0.

## Swing: the off-beat comes late

Straight eighths cut a beat in half. Swing makes the first eighth longer than the second. With a ratio r of long to short, the off-beat lands at

$$\frac{r}{1+r}$$

**By hand.** r = 2: the off-beat comes at 2/3 of the beat. r = 1: at 1/2, no swing.

**For real.** Our rule makes swing gentler as the tempo rises: 1.5 at 100 bpm, 1.3 at 200 bpm, a straight line between. At 132 bpm: 1.5 − 0.2 · 32/100 = 1.436. The off-beat lands at 1.436 / 2.436 = **0.5895**.

«ки» starts 13 eighths into the line, on beat 6.5, an off-beat. So:

- straight: 8 + 6.5 + 0.044 = 14.544 beats, or 4.793 s in the guide;
- swung: 8 + 6.5895 + 0.044 = 14.6335 beats, or **4.833 s**.

Swing delays «ки» by 41 ms. «флеш» gets longer by the same 41 ms: 1.5 beats become 1.589.

| Syllable | Start, beats | Length, beats | Pitch | Hz | Start in the guide |
|---|---|---|---|---|---|
| «флеш» | 13.044 | 1.589 | 67, G4 | 392.0 | 4.111 s |
| «ки» | 14.633 | 1.000 | 66, F#4 | 370.0 | 4.833 s |

## Why these two notes

Under «флеш» the band plays F#m7♭5: F#, A, C, E. Our G is not one of them. It rubs against the F# of the chord, one semitone away. Then the chord changes to B7 (B, D#, F#, A), and «ки» falls to F#, which is in the chord. So the word is a small story: tension, then release, on the word's stressed and weak syllables.

The computer does not know this. Our composer rules allow such a note if it resolves by step.

*In an LLM:* a text is a list of tokens with positions 0, 1, 2. A score is also a list of tokens, but position and length are written as numbers with a meaning in time. An LLM must learn rhythm from order alone; our score states it.

## Turn the knob: does ACE follow?

| Setting | Test | Result |
|---|---|---|
| Swing in the guide | electro-swing covers, 4 seeds | guide swung at 1.5 → covers swing 1.55-1.74. Asking for swing in the caption only → 0.98-1.07, so none |
| Low notes | Russian voice, notes below about E4, K = 0, 8 seeds | sung at pitch only 6-15 % of the time; with K = 2: 63-86 % |
| Words per second | the same guide at 60 or 90 bpm, 8 seeds | words recognised 51 % → 74 % |

The rhythm of the score is the strongest musical knob we have. ACE copies it from the guide and does not take it from the caption. More: [`swing_ratio`](parameters.md#swing-ratio), [`tessitura`](parameters.md#tessitura-median-note-of-the-tune), [`line_density`](parameters.md#line-length-and-notes-per-second).

## Where it breaks

- **Long vowels.** In our first slow blues 65 % of the singing time went to syllables longer than one second, and only 49 % of the words were understood. Three songs side by side, not a controlled test. Kirill's ear said the same. Rule: rhythm first, words second.
- **No gradient.** The score is made by rules and a language model, not by training inside this pipeline. No later mistake flows back into it. If ACE loses a word, *we* must change the line. The chapter on learning shows what stands in for the gradient.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Warn about long vowels before singing | they cost words and Kirill dislikes them | small | rule exists ([`max_syllable`](parameters.md#longest-syllable)); not yet a hard stop |
| Take ACE's results per line back to the composer | lines with many words or low notes fail more often | medium | idea |
| Feed notes to ACE directly, without a singer | no synthetic voice to copy | large | studied, no working way yet: `docs/research/2026-12-21-ace-direct-conditioning.md` |

Next: [the guide singer](singer.md).
