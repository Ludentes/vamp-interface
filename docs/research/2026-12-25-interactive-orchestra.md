---
status: live
topic: music-generation
---

# An interactive orchestra: music composed live from a conductor's input (2026-12-25)

Kirill: "I have this idea of interactive orchestra. When music is being composed in real life based on conductors input. Now the shape of this input is yet to be researched ... constrained by our
capabilities (can we add specific instrument, can tell the melody to go a certain place, can the input be an emotion to be achieved, etc). This needs a large research. But we need to
know what we can do in close to real time and on what hardware."

Status: idea with a first look at speed. Our times are measured; other projects' times are **their** claims, not repeated by us. Sources: `sources/2026-12-25-live-music/`.

## "Real time" has three speeds

Music gives us waiting time. At 100 beats a minute one 4/4 bar lasts 2.4 s, so a change that arrives on the next bar can feel natural.

| Speed | Must be ready in | Conductor's wish |
|---|---|---|
| At once | about 0.05-0.1 s (our working figure, to be tested) | tempo, louder and softer, stop, accent |
| Next bar | 1-2 s | bring in the flutes, tune goes up, darker chord, hold back |
| Next phrase or section | 5-20 s | new theme, build to a climax, "make it hopeful", other genre |

## Can we do it? By kind of wish

| Wish | With a score and sampled instruments | With a generator |
|---|---|---|
| Add a specific instrument | exact, at once | by description only; not sure to appear, may change the rest. Not measured by us |
| Take the melody to a certain place | exact: the composer writes the next bars to that note | follows our guide: 82-88 % of notes right in the genre scan |
| Tempo | exact | hard: the generator makes audio at a given tempo |
| Louder, fuller, calmer | exact | by description or by blending; not measured |
| Emotion | a table from feeling to means (mode, tempo, height, density, loudness), then checked by listeners | by description; not measured |
| Beautiful, real sound | weak: sounds like samples | strong |

So the exact wishes belong to the score, the sound to the generator. A live system probably needs both.

## Our own times today (RTX 5090, i5-12600)

| Step | Time | Note |
|---|---|---|
| Theory checks of a song | 0.03 s | after loading |
| Quick sketch, plain tone, 30 s song | 1.6 s | whole song at once |
| Band from the score (mix step) | about 6 s median, 16 s worst (70) | whole song, files on disk |
| Sung voice | 58 s median, 170 s worst (35) | processor work, whole song; too slow for live |
| Generator, one take of 20-190 s | 2-8 s median by run; first take up to 31 s | not live: whole take, one at a time, model reloaded by our memory setting |
| An agent composing a line | not measured | must be |

Nothing in our present chain is live, but it was never built for that: whole songs, files between steps, nothing kept loaded.

## What others reached

| Project | What it does | Their speed | Limits |
|---|---|---|---|
| **DEMON** (2026, open code, 318 stars, last change December 2026) | steers **our generator, ACE-Step 1.5 turbo**, while it plays; also Stable Audio 3, Magenta, YuE2 | RTX 5090: 12.3 versions of a 60 s song per second; some controls act in 14-81 ms, a new description or source in 112-649 ms. RTX 4090: 8.9 a second, RTX 3090: 4.2; about 12 GB used | no listening test at all (they say so); licence AGPL: if people use it over a network we must offer them the source of our version; singing in live use not shown |
| **Magenta RealTime 2** (Google, open weights) | endless instrumental music from description, sound example and **notes (MIDI)** | about 200 ms on Apple computers. Inside DEMON on a 5090: about 750 ms; small model 1.7 times faster than playing, large model 0.93 = too slow | no words; official live program only for Apple, on NVIDIA through DEMON, marked experimental |
| **Magenta RealTime 3** | plays bass, drums or other parts along with live sound | on a 5090 1.4-1.7 times faster than playing, about 750 ms | same |
| **Dome Conductor**, Tekniska museet, Stockholm (opened 2025; https://www.ivar.studio/projects/dome-conductor/, paper https://arxiv.org/abs/2604.27957) | visitors conduct a recording of the Swedish Radio Symphony Orchestra (first 90 s of Beethoven's Fifth) with their arms; camera only; a short instruction film first; the players get unhappy or applaud; field study with 23 people | only the tempo changes | hesitant movements were read badly; changes could lag by beats |

**What DEMON's authors say it cannot do** (their "Limitations"): it cannot place a note, enforce a chord or guarantee a beat; it reworks a piece of fixed length and does not run on without end. The paper says the source sound is
read once at the start; **the newer code can replace parts of it while the piece plays**, so a live score can feed it. It changes *how* the music is played, not *what* is played.

The dome is the nearest to the idea and to our museum product, and it shows the open space: there the music is a recording. **Nobody we found lets a visitor's conducting change what is composed.** This was a short search, not proof.

Full reading of the dome: `2026-12-25-dome-conductor.md`. What wish words mean in music: `2026-12-25-words-to-music-map.md`.

Full reading of DEMON, with its hand, face and agent controls and what we can take: `2026-12-25-demon-analysis.md`. MiniMax-Music3 inside it writes on endlessly and takes a new description in about 3.6 s, the first model here that changes *what* is composed.

## The session Kirill describes (2026-12-25)

"User provides a start. Then the auto composer starts. Then user asks for more tempo, or genre change, or some instrument (or voice for that matter) and we can adapt in real time?"

**Judgement: plausible, not shown by us.** The composer always stays a few bars ahead; a wish throws away the bars not yet played and writes them again. Music hides the wait if the change lands on a beat, bar or phrase.

| Wish | Lands on (target) | How | State |
|---|---|---|---|
| Start: hum, tap, a few notes, or a mood | before the music | notes from the voice, then key, chords, tempo | not built |
| Tempo | next beat | score player | not built; easy |
| Add or remove an instrument | next bar | new part from the same chords | not built; parts exist only for whole songs |
| Genre | next phrase, with a short fill | other band pattern, same tune and chords | we have patterns for jazz, blues, electro-swing; the rest are to be written |
| Tune higher, darker chords, build up | next bar or phrase | composer rewrites the bars ahead | composer checks are fast; live writing not built |
| **Sung voice with new words** | not live today | 110-144 s for a 40-50 s song | hardest part. Ways round: verses prepared before the show; a wordless choir from samples; a faster singer program |
| Beautiful generated sound on top | after the exact change | live score written into the generator's running source | seen in DEMON's code, not tried by us; tempo change is the doubtful one, because the piece has a fixed length |

**Who composes live:** a language model is probably too slow for the next bar (not measured). So rules write the next bars, and the model plans the next section ahead: theme, build-up, ending.

**Order:** score player with five wishes; then the start from the user and genre change; then generated sound; live voice last.

## Shape of the input (to research)

Buttons and sliders first: they test the music without the problem of reading arms. Later: hand and body tracking, a baton, a phone, voice ("more hope"), several visitors at once.
Rule: few wishes, each clearly heard. A wish nobody can hear in the result should not exist.

## Hardware we have

| Machine | Guess for live use |
|---|---|
| RTX 5090, 32 GB | everything above, by their numbers |
| RTX 3090, 24 GB (the shard) | DEMON at 4.2 versions a second by their numbers: usable, slower |
| Office boxes | cards unknown: must be listed |
| Ordinary computer, no card | score with sampled instruments only |

## Research plan

1. **Time everything from today** (`scripts/timed.py`, `docs/guides/timing-experiments.md`).
2. **Spike A, generator live:** run DEMON here with one of our guides. Measure ourselves: change to sound; does the tune stay; do seams or jumps annoy; does singing survive.
   It ends the generator branch if the tune is lost or the sound jumps.
   A changed tune means writing new sound into the source; measure how long until it is heard and whether the change is smooth.
3. **Spike B, score live:** eight bars that never stop, sampled instruments, five wishes: faster, louder, add flute, go up, darker. Each must land on the next beat or bar.
4. **Spike C, both:** B's score feeds a generator. Possible with ACE-Step in principle: DEMON's newer code does it. We build our own (Kirill, 2026-12-25: DEMON is a yardstick, not a part). Others: Magenta RealTime 3, which takes live sound; or rendering the next phrase ahead.
5. **Which wishes do people hear?** Blind: play before and after, ask what changed. Emotion words included.
6. **Input:** what do conductors and visitors do; hand tracking; the museum side.
7. Wider reading: conducting systems, adaptive game music, live accompaniment, emotion and musical means.

Order: B first, since only the score can obey exact wishes. A and B are independent and small. The large research on input comes after them, because they decide which wishes exist.

The Workshop (`2026-12-25-human-led-iteration.md`) is the same thing at a slower pace: a person says a wish, the system changes one thing. Its table of wishes and causes serves both.
