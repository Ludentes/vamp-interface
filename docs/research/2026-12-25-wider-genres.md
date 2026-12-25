---
status: live
topic: music-generation
---

# How ready is the system for more genres? (2026-12-25)

Kirill asked: "We've been working with jazz and blues. But how ready is our system for wider set of genres? Can we add
them?" Answer: yes. The composer is ready for many of them; the band patterns and the listening are done per genre.
Read from the code today; nothing new was rendered. Hip-hop, trance and metal are costed in
`2026-12-22-theory-gaps-and-new-genres.md`.

## What exists

Five style profiles (`scripts/music_spec/styles.py`) and five band textures.

| Style | Composer rules | Band | Sung covers | Kirill's ear |
|---|---|---|---|---|
| Jazz (swing) | yes | yes | yes | accepted, RU and EN |
| Blues (shuffle) | yes | yes | yes | accepted, RU |
| Modal soul-jazz | yes | yes | yes, recall 0.95 with K=3 | no verdict found |
| Electro-swing | yes | yes, old texture | yes, recall 0.87 | first run was a baseline; rebuild planned |
| Common practice (piano ballad) | yes | piano only | yes, older songs | older recipe |

## Ready by part

- **Harmony, scales, form, pushes: ready.** A genre is mostly a block of data.
- **Meter: composer and piano texture take 3/4, 6/8, 12/8 and more.** The three pattern-engine textures and electro are
  4/4 only. No sung cover in another meter was found.
- **Band: the main work.** Bass, chords and drums are written in code per genre (`patterns.TEXTURES`). The kit has kick,
  clap, snare, hat and ride only.
- **Singer: one female range (A3-A5).** No male voice, duet, backing voices or rap.
- **Form: sung sections only.** No builds, drops or solos.
- **Generator: ACE follows the guide's timing and does not swing from the caption.** Each style so far needed its own
  guide work and listening.

## Genres by cost

| Cost | Genres | Needed |
|---|---|---|
| Low | bossa nova, waltz, pop, disco, funk | a profile, one or two patterns, a caption, a song |
| Medium | reggae, tango, rock, vocal trance | new patterns and sounds; power chords for rock |
| High | hip-hop, metal, club EDM | rap or male voice; instrumental sections for EDM |

These groups are a judgement from the code, not a measurement.

## Idea: a genre scan before building any band

Swing needed a band in the guide because ACE does not swing by itself. Straight-eighth genres may not need one: a
voice-only guide plus a genre caption could be enough. If so, most new genres cost a profile and a caption. Untested.

Test: one short tune in straight eighths, voice-only guide, one caption per genre (pop, disco, bossa nova, funk,
reggae, rock), same seeds and the recipe's settings. Questions: is the genre recognisable, do words and tune hold?
A genre that is recognisable needs no band patterns. One that is not gets a texture, or waits.
Limit: one tune does not fit every genre, so a failure may be the tune's fault.
