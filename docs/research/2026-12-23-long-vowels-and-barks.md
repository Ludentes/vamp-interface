---
status: live
topic: music-generation
---

# Long vowels, barks and dropouts: the jazz listening verdict (2026-12-23)

Kirill on `exp_output/fundamentals_acceptance/listen_jazz_groove/`:
- A (voice-only guide): "19th second full loss of audio is very strange. Generally mediocre but this is more about how
  words sound and general rythm for this."
- B (band guide, vocal +4 dB): "several barking sounrd (literal barks). For exampl on 0:34"
- C (same take as made): "also has barks. General long vowels are not good. We need to fully rewrite text and more
  importantly chnage the rythm picture."

So none of the three guide types rescues this song. The words-against-groove question is parked: the song itself is
rewritten first.

## What the measurements say

**Long syllables** (from the `.lead` drafts, ties included):

| Song | Median syllable | Longest | Share of sung time on syllables > 1 s | Voice-only (modal: band) K=3 recall |
|---|---|---|---|---|
| Modal | 0.62 s | 0.94 s | 0 % | 0.95 |
| Jazz | 0.75 s | 4.0 s | 69 % | 0.81 |
| Blues (60 bpm) | 1.0 s | 3.5 s | 65 % | 0.49 |

Three songs are a pattern and not a proof, but the ear and the word scores agree. It also gives a second reading of the
blues result: a faster tempo shortened the held syllables as well as the lines, so "line too slow" and "syllables too
long" are not separated yet.

**The bark at 0:34** is in our guide. "Про-" is a lone eighth (0.25 s) after a rest and before the closed "п". In the
guide its 0.1 s levels go −40, −12, −44 dB, and ACE copies the shape. Every line of this draft opens with the same
figure: rest, one eighth at full level, then a long hold. Checked at 0:34 only; the other barks are assumed to be the
same figure.

**The dropout at 0:19** is a silence copied from the voice-only guide (`diagnosis_recall/dropouts.py`): four in that
take, and dropouts in 2 of the 8 voice-only takes. The take was picked on word recall alone; the picks need a dropout
check.

## Rules for the next drafts (first values, to be calibrated by ear)

- No syllable longer than about 1 s; a line's last syllable is at most about 1.2 s.
- No lone short note between a rest and a long note. A pickup is at least two syllables, or it leads into a note at most
  about 3 times its length.
- More syllables, in speech-like groups: about 2–4 per second inside a phrase.
- Length comes from more words or from band bars, never from a stretched vowel.
- Rank takes with a dropout check as well as word recall.

Once a rewritten song passes by ear, these become composer validators in seconds, not beats, so they hold at any tempo.

## Rhythm direction for the jazz rewrite (Kirill, 2026-12-23)

"Can we go for something like putting on the Ritz as far as general rythm goes?" Taken as a general rhythmic idea:
- a short phrase shape repeated so that its accent lands on a different part of the bar each time (groups of 3 or 5
  eighths against 4/4), then a phrase that lands square on the beat;
- clipped, talky syllables, almost nothing held, and a smoother bridge.

This is a technique and not a quotation: our own grouping, melody, words and chords, and no title or artist name in
files, captions or style names. Possible limits to watch: the jazz profile's push cap (30 %), and whether ACE follows
displaced accents, which no cover has tested.

## Pause test: band only between phrases (2026-12-23, `exp_output/fundamentals_acceptance/spike_gap_band/report.md`)

Voice-only covers of the corrected old song had a dropout before the outro in 8 of 8 takes, the gap-only band in 5 of 8,
the carved band without bass in 3 of 8. Only the carved band swings (1.33 against 1.09 and 1.02). Recall was 0.75, 0.72
and 0.67; the differences are not resolved at 8 seeds. So a voice-only guide trades a few words for holes in the sound,
which the word score does not see. For songs with rests, a carved band guide is now the first choice to test.
