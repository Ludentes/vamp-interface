---
title: Eight more lessons for the playground
status: current
version: 1.0
last_verified: 2026-12-25
owner: Kirill
area: music-generation
audience: dev
depends_on:
  - docs/superpowers/specs/2026-12-23-theory-playground-design.md
  - docs/guides/playground-glossary.md
  - docs/research/2026-12-23-missing-theory-lessons.md
---

# Eight more lessons for the playground

## Changelog

| Date | Change |
|---|---|
| 2026-12-25 | First version, written with the build |

Kirill, 2026-12-25: "Let's build all the lessons." That is the seven course lessons from the comparison with eight
textbooks, and "What makes a genre?". The game "Guess the word" and the lesson "Make it darker" are not part of this: both
rest on words that listeners have not confirmed yet.

## The lessons

One lesson, one question, one thing that differs. The answer comes after listening.

| Order | Lesson | Versions | What differs | Bars |
|---|---|---|---|---|
| 1 | Home note (existing) | original, open end | the last note of a verse | |
| 2 | Dominant (existing) | original, IV, i | the chord before home | |
| 3 | How does a phrase end? | original, half close, surprise | the closing chord; in B the last note too | 7-10 |
| 4 | Major or minor | original, major | thirds and sixths of the verses, and their chords | 3-10 |
| 5 | What are blue notes? | blues with, without | G in the voice against G# or F# | 3-6 |
| 6 | Syncopation (existing) | original, square | where stresses fall | |
| 7 | What is swing? | original, straight | when the notes between the beats sound | 1-8 |
| 8 | Why does a tune stay in your head? | original, no motif | whether the lines share a beginning | 3-10 |
| 9 | Verse, chorus, middle | original, middle like the verse | tune and key of bars 19-26 | 17-24 |
| 10 | Why do some words fit a tune | square, wrong stress | which syllable gets the beat | 3-10 |
| 11 | What makes a genre? | rock, pop, bossa nova | the description given to the music model | 2-9 |

## Decisions

- **One change at a time, and it is tested.** `pipeline/lesson_variants.py` makes a version from the lead sheet by one rule.
  `tests/test_lessons.py` checks on the exported songs, in both languages, that nothing else changed and that the counts in
  the texts are right.
- **The band is shared** where only the voice differs, so nobody hears a difference in the band that is not there.
- **Lesson versions stay out of the song page** (`lesson_only`): it is about the choices we made for the song.
- **The words lesson compares with the square rhythm**, not with the original. Otherwise the wrong stress and the
  syncopation would change together.
- **The motif lesson says that the rhythm comes back in both.** A version with new rhythms too would need new places for
  the words, and then two things would differ.
- **The form lesson says that this song has no chorus.** It shows verse and middle; the chorus is only explained.
- **Genre versions are recordings by the music model**, with the same sung part and the same seed. They have one track and no
  volume sliders. They are equally loud (-17 LUFS). The text says that a model does not always hit a genre.
- **Two small songs exist only for lessons** (`umka-blues`, `umka-genres`, each in both languages), without steps.

## Not confirmed

- That a listener hears blue notes as style and not as a mistake. Our synthetic voice holds the lower note exactly;
  singers slide.
- That listeners recognise the three genres. Kirill's genre listening files are still open.
- That three versions with one difference in the last bar (phrase ends) are easy to compare.
