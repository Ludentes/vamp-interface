---
status: live
topic: music-generation
---

# Do we use the theory fully, and how to test the composer (2026-12-25)

Kirill: "Are we fully using the music theory, the gravity, the resolutions? ... can we check our composing capability via asking
an agent to compose some well known tunes. I mean if the composer can produce something from Imagine Dragons based on input then
we are on the right road". Status: assessment from the code, test proposed, nothing run.

## What the theory does today (read from `staged.py`, `harmony.py`, `score_spec.py`)

| Idea | In use | How |
|---|---|---|
| Resolutions | yes | leading tone rises, sevenths fall, borrowed notes resolve; a violation is refused, per style |
| Notes outside the chord | yes | passing, neighbour, suspension and so on; an unprepared one is refused where the style forbids it |
| Gravity at line ends | yes | the skeleton must reach a suitable note for each cadence |
| Harmony, one climax line, gap after a leap | yes | rules and scores |
| Tension over the whole song | no | no planned curve; tension is only handled chord by chord and at line ends |
| Motif and its development | partly | the score rewards similar contours; the motif is not something the composer plans and varies |
| Hook, memorability | no | nothing measures it; left to the agent and the ear |
| Dynamics, builds, drops, layers | no | not in the score format |

So the theory mostly works as a **grammar check**: it stops wrong notes. It does not make a tune worth remembering. The scores show the
same limit: jazz v6, blues v4 and the quick tune of the genre scan get 0.82-0.90 for melody, so they cannot tell a liked
song from a quick exercise. (The scan tune has not been judged by ear.)

## Why "compose a known song" is a poor test as worded

- An agent asked for a known hit recalls it. That tests memory, not composing.
- A copy of a protected song is of no use to us and should not end up in our files or on the site.
- Much of that band's effect is sound: stomping drums, a strained male voice, layers, quiet against loud. We have none of these in the
  score. A failure would not say whether the tune or the sound was at fault.

## Proposed test: three questions, separated

1. **Can our chain carry a great tune?** Take famous tunes in the public domain, note for note, through the same guide, covers and mix. If a great
   tune sounds dull, the chain is the limit, not the composer.
2. **Can the composer write to a hard brief?** Brief: the features of a modern stadium anthem (slow heavy beat, minor, short shouted
   lines, quiet verse, big chorus, a hook of a few notes), with no band or song named. New words and tune. Three arms: our staged composer; the same agent
   with the brief only, no stages or rules; the generator alone from words and description. Several songs per arm, not one.
3. **Is it memorable?** Blind. Which would you play again? After a break: which can you hum? One listener is a first look; the listeners' page gives more.

| Result | Meaning |
|---|---|
| Public tunes sound great, ours do not | work on the composer: motif, hook, tension curve |
| Public tunes sound dull too | work on guide, band and dynamics first |
| Agent alone equals the staged composer | the rules add safety, not quality; simplify |
| Generator alone wins | use our score only where exact tune and words matter |

Limits: the anthem needs a male or belted voice and loud/quiet sections that we lack; compare arms with the same singer range, and judge tune and
sound separately (also as plain piano and voice).
