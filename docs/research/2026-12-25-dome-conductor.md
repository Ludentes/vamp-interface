---
status: live
topic: music-generation
---

# The Stockholm dome where visitors conduct an orchestra (2026-12-25)

What it is, how it works, where it fails, and what we can take. All numbers are the makers'; we have not seen it live.
Best link to share: https://www.ivar.studio/projects/dome-conductor/. Paper: https://arxiv.org/abs/2604.27957 (April 2026).
Copies: `sources/2026-12-25-dome-conductor/`, the paper in `sources/2026-12-25-live-music/`.

## What a visitor gets

- Place: Wisdome Stockholm, the dome theatre of Tekniska museet. Opened 2025, "hundreds of visitors so far" (IVAR).
- The visitor stands in the middle, life-size players around them on a 180° picture: the Swedish Radio Symphony Orchestra, recorded with its conductor Daniel Harding. He is left out of the picture; the visitor takes his place.
- About 90 seconds: the opening of Beethoven's Fifth. A short film teaches the basic movement while people wait.
- On screen: a moving line of notes shows where the music is; optional figures of the real conductor and of the visitor; at the end, the visitor's tempo against the original.
- Made by KTH (Hedvig Kjellström, Mert Mermerci), IVAR Studios and SMASH. Money: WASP and SeRC, two Swedish research programmes. One event also had a workshop where children train a small device to know gestures.

**Only the speed changes.** The music is a recording that plays faster, slower, or waits.

## How it works

1. An ordinary camera; MediaPipe finds the upper body, 9 points are used, 20 times a second. No suit.
2. A small network (three LSTM layers) says where in the bar the movement is. It learned from 130 recordings of 12 people, most of them professional conductors, moving to the same recording.
3. Beats are picked out; the speed comes from the middle value of the last three gaps between beats.
4. The sound is stretched without changing its height; at the held notes the orchestra waits for the next upbeat.
5. The picture is made in Unreal Engine.

## What went well and badly

| Seen | Detail | Lesson for us |
|---|---|---|
| **Too slow to follow** | a change of speed is noticed only after 2-4 beats; players notice within one. The professional conductor: "they are not listening" | a wish must be answered, at least by a sign, within a beat |
| Steady beats steadiness | using only the last gap felt like a "goldfish orchestra"; the middle of three felt most real | filter the input: ignore one odd move, follow a repeated one |
| Beats and bar starts apart by | 0.16-0.19 s on average for three testers | a first yardstick for our own timing |
| Soft, unsure movements | read badly: the network knew only confident conductors | train on, or design for, ordinary visitors |
| A child did well at the first try; someone who had tried before did better than a beginner | 23 people in the field study, three cases described | a short practice round matters more than musical training |
| 20 looks a second | the heavy picture limits it, movement data gets noisy | keep reading the input separate from drawing |

The limits are honest: three people in the control test, three chosen cases from 23 visitors, no question about joy or return visits.

## Older relatives

Personal Orchestra (House of Music, Vienna, 2004) and You're the Conductor (children's museum, Boston, 2004) also play recordings faster and slower.
**Home Conducting (Friberg 2005)** is titled "control the overall musical expression with gestures": the nearest to our word map by gesture. **Not read yet; read it before we claim anything is new.** Same for Dream (Nordin 2024), interactive music for performance.

## Where we could differ

There the visitor leads a finished performance. Ours could change **what is composed**: which instrument, how tense, where the tune goes. We found nobody doing that for visitors, after a short search and with the two unread works above.
Its weak spot, delay, is where composed music may help: a wish can be acknowledged at once by a small sign (a drum fill, a light), and carried out on the next bar.
