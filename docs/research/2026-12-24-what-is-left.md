---
status: live
topic: music-generation
---

# What is left: playground, number guide, song pipeline (2026-12-24)

Kirill asked for the big picture. Read from the backlog, the code and the plans that day. A snapshot: the backlog stays the to-do list.

## Playground

**Works:** three lessons (home note, dominant, syncopation) and the song step by step, Russian and English, versions in sync.

- **Before colleagues get it:** CHiAKi instead of Awata in the sung parts; credits page; the server that saves answers; "Help us choose"; "Something sounds wrong"; the report (`2026-12-24-listeners-through-the-playground.md`).
- **To be a real course:** about seven more lessons (major or minor, phrase endings, swing, why a tune sticks, form, words and tune, blue notes).
- **Later:** the "under the hood" part, first piece "Where do the words live?"; the visitor makes something of their own.

## Number guide

**Finished as a document:** nine chapters, the parameter book, reviewed. It waits for Kirill to read. Left: corrections after reading. Optional: a real small LoRA run, since the learning chapter shows one step and not a trained result.

## Song and jingle pipeline

**Works in pieces:** staged composer with checks, sung guide, covers, measures, ranking. Jazz and blues are accepted by ear in Russian, jazz in English.

**Missing for songs:**

1. One command from brief to finished song. Today every song has its own folder of scripts, and the words and tunes of the accepted songs were written by hand in the chat with these tools.
2. The lessons of the last days as automatic checks: word borders, syllable length in seconds, lone short notes, product name on a long note.
3. A loop: covers lose a place, so rewrite that place and try again. Done once by hand, it worked.
4. Finishing: loudness, clean start and end, MP3 with a sheet of how it was made.
5. More styles that pass the ear.

**Missing for jingles:** we have found no jingle made so far. A 15 or 30 s form with the name as the hook; whether ACE holds words and tune at that length (untested; short excerpts once behaved differently from full songs); several different ideas per brief to choose from; exact length; a version without singing for a voice-over.

**For other people to use it:** songfirst phase B (move composer, guide and covers there) and C (the check before publishing). Phase A is done.

## Suggested order

1. **One jingle, by hand, with the tools we have.** It shows what a jingle needs before we automate anything.
2. The one-command pipeline, built around songs and that jingle.
3. The office playground with saved answers: it can then ask about the jingles too.
4. Lessons and "under the hood" after that.
