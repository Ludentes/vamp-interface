# Learning: which way the mistakes travel

So far we walked forward: note → voice → latent → song. A network learns backwards: a mistake at the end is passed to every number that caused it. The [generator chapter](generator.md) does this for one attention head and for LoRA. This chapter does it for the whole path: what each network was taught, where the push stops, and what we do where it stops.

**Where the numbers come from.** Two real gradients on the take `chiA_s6`: through the rounding of code 21, and through the sound decoder. Nothing was trained or saved.

**How sure we are.** Measured, unless marked *(source)* or *(inferred)*.

## Words you need

- **Loss:** one number that says how bad the result is.
- **Gradient, push:** for each number: how fast the loss grows if this number grows. We step the other way.
- **Chain rule:** the push through several steps is the product of their slopes.
- **Frozen:** a network that we use but do not change. The push may still travel *through* it.

## You are here

```mermaid
flowchart LR
  S["Score<br/>rules"] --> G["Guide singer<br/>5 networks"] --> M["Mix<br/>arithmetic"] --> E["Encoder"] --> C["Codes<br/>rounding"] --> D["Generator"] --> A["Decoder"] --> J["Judges"]
  J -.->|"possible, never done"| A
  A -.->|"possible: measured below"| D
  D -.->|"trained"| C
  C -.->|"with a trick"| E
  E -.->|"possible, never done"| M
  M -.->|"possible, never done"| G
  G -.-x|"wall: choices"| S
```

*Solid: forward. Dotted: the push. An x is a wall: nothing can pass.*

| | What | Clock |
|---|---|---|
| **In** | a loss: one number at the end | |
| **Out** | one push for every number before it | the same clocks as on the way forward |

## The chain rule in one line

If y = 2x and L = y², then for x = 3: y = 6, L = 36. The slopes are 2y = 12 and 2. The push on x is 12 · 2 = 24. Check: x = 3.001 gives y = 6.002 and L = 36.024. The loss grew by 0.024, which is 24 · 0.001.

Every network here is a longer chain of the same kind.

## What each network was taught

| Network | Its task in training | Loss |
|---|---|---|
| Guide singer: length | give each sound the recorded length | squared difference *(source)* |
| Guide singer: pitch, tension, breath | walk from noise to the recorded curve | flow loss *(source)* |
| Guide singer: acoustic network | walk from noise to the recorded mel | flow loss + 0.2 · error of the rough picture *(source: DiffSinger's default)* |
| Vocoder | sound like a recording | fool several discriminators + 45 · mel difference + extra sound losses *(source: the notes of CHiAKi's vocoder)* |
| Encoder and decoder | give the sound back | spectrum + fool a discriminator + cloud *(source: Stable Audio Open; ACE confirms the last two)* |
| Codes | keep what the generator needs | no own loss that we know of; the push comes from behind |
| Generator | walk from noise to the song | flow loss, then distillation *(source)* |
| Recogniser | write the right letters | CTC, below *(source)* |
| Taste model | give the marks people gave | predict the marks *(source)*; the exact loss is not given |

**Every network had its own school.** None was trained on *our* goal: this song, these words, these notes. That is one likely reason for weak joints, and a good reason to test the chain as a whole.

*In an LLM:* a chatbot has one network and one chain. First it learns to predict text, then it is rewarded for good answers. The second step works on the final goal. Our chain has no such step.

## Two losses worth knowing

### A network as a teacher (GAN)

A spectrum loss alone makes a dull sound: if two sharp versions are possible, the middle of both costs least. So a second network, the **discriminator**, learns to tell recordings (1) from copies (0), and the first learns to be taken for a recording.

**By hand.** The discriminator gives our copy 0.3. The loss is (0.3 − 1)² = 0.49. The push on its answer is 2 · (0.3 − 1) = −1.4: "be more like a recording". This push travels back *through the discriminator*, which knows what gave the copy away, into the vocoder. Then the discriminator gets its own lesson, and so on.

So a network that judges can also teach, if the push can travel through it. Our measuring programs of the [judges chapter](judges.md) are not used this way.

### Letters without a timetable (CTC)

The recogniser is trained with sound and text, without anyone saying *when* each letter comes. CTC adds up all ways to write the text.

**By hand.** Two time steps. The chance of "a" is 0.6, then 0.5; the chance of blank is 0.4, then 0.5. The text is "a". Three ways lead to it:

- a, a: 0.6 · 0.5 = 0.30
- a, blank: 0.6 · 0.5 = 0.30
- blank, a: 0.4 · 0.5 = 0.20

Together 0.80, so the loss is −ln 0.80 = 0.22. The most likely ways get the most push. So the network finds the timing alone, like the reading heads in ACE.

## Through the staircase: the push and the codes

Rounding is flat between its jumps: slope 0, so nothing would ever learn. The **straight-through estimator** says: round on the way forward, and on the way back act as if you had not.

**For real.** Code 21, with the authors' rounding. As a loss we take the squared distance between its five hint frames and the guide's own latent. (This is a made-up goal, to have something to push with: 2.05 before any change.)

| Slot | raw | push on the value | slope of the squash | slope of the limit | push on the raw number |
|---|---|---|---|---|---|
| 0 | 4.531 | 0.178 | 0.0014 | **0** | **0** |
| 1 | 0.155 | −0.270 | 0.982 | 1 | −0.265 |
| 2 | −0.367 | −0.177 | 0.903 | 1 | −0.160 |
| 3 | 0.271 | −0.015 | 0.954 | 1 | −0.014 |
| 4 | −1.016 | 0.162 | 0.550 | 1 | 0.089 |
| 5 | 0.953 | 0.056 | 0.587 | 1 | 0.033 |

Each row is a small chain: −0.2695 · 0.982 · 1 = −0.265. Rounding itself counts as slope 1.

**No push gets through slot 0.** Its raw number 4.531 is far past the limit. The value is 1, and stays 1 if the raw number moves a little. In our guide 31 % of all slot values are past the limit, and 61 % in slot 0. For these this path is closed. The matrix in front of slot 0 still learns, because all codes share it: 128 of our 328 codes are inside the limit there and give it a push. Only code 21 has no say.

## Through a frozen network: could we steer the sound?

The generator was trained on latents only. But the decoder is made of filters and bends, so a push can travel from the *sound* back to the latent. We tried.

**The goal:** in the vowel, 4.2 to 4.4 s, make the range 2-4 kHz louder. This is where a voice gets its presence. Loss = −ln(energy there). The push arrives at all 64 channels of the frames around the word.

- 95 % of it lands in the five frames of those 200 ms. The decoder is local, as the [latent chapter](latent.md) showed from the other side.
- The strongest channels are 19, 29, 14 and 56. Three of these were also among the four that changed the sound most when frame 108 was erased.

Then we moved the latent against the push and listened with numbers:

| Change of the latent | Promised | Measured |
|---|---|---|
| 0.1 % | +0.21 dB | +0.21 dB |
| 1 % | +2.08 dB | +2.03 dB |
| 10 % | +20.8 dB | +16.1 dB |
| 30 % | +62.4 dB | +28.9 dB |

![Promise and result of a step](img/learning-decoder.png)

*What to notice: for small steps the gradient keeps its word. For big ones it promises too much, just as with LoRA in the generator chapter.*

**Check the first promise:** size of the push 0.963, size of the latent 49.7, step 1 %: 0.963 · 49.7 · 0.01 = 0.479. In dB (times 10 / ln 10 = 4.343): 2.08. ✓ "Size" is the square root of the sum of squares, here over the 46 frames (1.84 s) around the word.

So a step of one percent of this 1.8 s piece gives two decibels. Most of it lands in five frames, and there it is about 3 %. An equalizer does that too, and more simply. The interesting part: any goal we can write as a formula on the sound has such a push, for example less ringing, or a recogniser that is surer of a word. We tried only this one easy goal; whether the others help is open. The risk is known: such a push can make a speech recogniser read any sentence from a sound that hardly changed *(source)*. It pleases the recogniser and not the ear.

## Where the push stops, and what stands in for it

**It cannot pass:**

| Wall | Why | What we use instead |
|---|---|---|
| Score | notes and words are choices, not numbers that can move a little | rules, a language model, Kirill |
| Rounding | staircase | straight-through |
| Recogniser's text | a finished text has no slope; its letter chances do | recall as a score |
| "I like it" | nobody can differentiate Kirill | listening sets with hidden names |

**It could pass, but nobody does it:**

| Place | What is in the way | What we use instead |
|---|---|---|
| Guide singer → ACE | separate programs, made by other people | compare singers and settings on 8 seeds |
| New noise in every render | once drawn, noise is only a number that is added; it must be held still | generator: fix the seed; singer: save the audio |
| Five generator steps | five times 24 layers must be kept in memory | keep or drop takes |

### Best of N is learning too

Eight takes, keep the best one: the average of a score rises, and no gradient is needed. In one test ACE's own word score picked the take: its recall was 0.92, the average take had 0.84 (songs made from text alone, not covers).

**By hand.** If one take in four is good, then with 8 takes the chance that none is good is 0.75⁸ = 0.10. So in 90 % of the cases there is a good one. But this holds only if the takes fail *independently*, and they do not: most lost words are the same in every take ([judges](judges.md)). For those, change the line. The price: 8 times the work, and nothing is remembered for the next song.

The gradient is the opposite: expensive once, and remembered. **LoRA is the way to remember.** Our kept takes could be part of its training data. Only part: a take the model made itself teaches it little new, as the [generator chapter](generator.md) shows, so songs from outside are needed too.

### Comparing settings is a gradient by hand

Change one setting, measure 8 seeds, keep the better side. That is a slope measured with two points. The noise is large, so we write the rule *before* we look, and compare the same seed on both sides. The rounding test in the [codes chapter](codes.md) is an example where the rule said no to something we expected to work.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Push a weak word through decoder and recogniser into the latent | would repair one word without a new take | medium: the recogniser hears the separated voice, so the push must cross the separation network too | idea. Danger: fooling the recogniser without helping the ear |
| Give up a take early | after one step most is settled | medium | idea |
| Small LoRA on our best takes | remembers what best-of-N finds | large | needs more liked songs |
| Reward for word attention, as ACE's authors describe | our model did not get that lesson | large | their scoring code is public |

## Sources

Text copies are in `docs/research/sources/`, most of them under `2026-12-24-number-guide`.

- DiffSinger's code and settings; CHiAKi's vocoder notes and training settings. HiFi-GAN: arXiv 2010.05646.
- Encoder and decoder: arXiv 2407.14358, 2602.00744. Generator and the reward for word attention: arXiv 2602.00744, section 4.
- CTC: Graves and others, 2006. SongEval: arXiv 2505.10793. Straight-through: arXiv 1308.3432.
- A recogniser fooled on purpose: Carlini and Wagner, arXiv 1801.01944.

Back to the [front page](README.md).
