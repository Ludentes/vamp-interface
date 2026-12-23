# Brief: rewrite the jazz song, rhythm first (2026-12-23)

Kirill rejected the current song: long vowels sound bad, short stabs sound like barks, "we need to fully rewrite text and
more importantly change the rhythm picture". Read first:
- `docs/research/2026-12-23-long-vowels-and-barks.md` (the verdict, measurements, rules);
- `docs/research/2026-12-21-umka-product-brief-for-lyrics.md` (what the song may say);
- `docs/research/2026-12-21-adversarial-lyrics-review.md` (the checklist readers will use);
- `docs/research/2026-12-20-composing-process-handbook.md`, *Jazz standard* and *How chords resolve*;
- the old song, `data/song_spec/drafts/fundamentals/jazz_ru_a1.lead` and `data/song_spec/lyrics/umka_jazz.ru.txt`, for
  the file formats. Do not reuse its lines or its rhythm.

## Deliver, in this folder
1. `rhythm.md`: the rhythm picture before any words. Two or three contrasting 2-bar rhythmic cells for the A sections and
   one different idea for the bridge, written on an eighth grid with stresses and rests. Say why each swings: off-beat
   entries, pushes, phrase ends short of the barline. Choose one set.
2. `umka_jazz_v2.ru.txt`: new Russian lyrics fitted to that rhythm. AABA, 32 bars, conversational, one image per
   section, the bridge changes the view, Umka named once in the closing hook. Natural spoken Russian; no word chosen only
   for the rhyme.
3. `jazz_ru_v2.lead` with its compiled `.abc` and `.lyrics.json`: new melody, 4/4, key Bb with a bridge key change if it
   helps, 120–138 bpm (your choice, with a reason), style `jazz_standard`.

## Hard rules
- In seconds at the song's tempo: no syllable over 1.0 s, except line-final at most 1.2 s; no lone short note between a rest
  and a note more than 3 times its length; inside a phrase 2–4 syllables per second.
- Rests between phrases are at most 2 beats; a longer hole goes silent in a voice-only guide.
- Stressed syllables on strong beats or on a deliberate push the style allows. No consonant cluster on an off-beat eighth.
- Melody range at most an octave plus a third; no note so low that `--tessitura 67` cannot keep everything at E4 or above.
- Our own melody and words: no quotation of any existing song.

## Check
Compile with `.venv-music/bin/python -m scripts.music_spec.compose FILE.lead`; then `scripts.music_spec.score_spec` and
`scripts.music_spec.phrase_check` (both with `-m`), as in `exp_output/fundamentals_acceptance/jazz/report.md`. Write a
small script here that prints every syllable's duration in seconds and checks the hard rules. Fix the song, not the
checkers. If a composer validator forbids something the rules ask for, record its exact message; do not change `scripts/`.

## Rules
Time-box 1.5 h. progress.md after each deliverable; report.md with the lyric, the rhythm in one line per phrase, all
check outputs, and rejected alternatives. Do not touch `data/`, `scripts/` or the old files. No subagents. Commit with
`git add -- <paths>` then `git commit -m ... -- <paths>` (never `git add -A` or `git stash`), message ending
`Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`; push. Return: the full lyric, tempo, syllable statistics,
check results, commit, files outside commits, doubts.

## Added 2026-12-23: rhythm direction from Kirill
"Can we go for something like putting on the Ritz as far as general rythm goes?" See *Rhythm direction for the jazz
rewrite* in `docs/research/2026-12-23-long-vowels-and-barks.md`. It leads deliverable 1. General idea only, no quotation.
