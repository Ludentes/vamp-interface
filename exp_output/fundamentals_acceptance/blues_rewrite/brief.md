# Brief: rewrite the blues, rhythm first (2026-12-23)

Kirill, on the jazz: "General long vowels are not good. We need to fully rewrite text and more importantly chnage the
rythm picture." The jazz was rewritten that way and its covers went from about 0.75 to 0.91-0.94 of the words. The old
blues has the same fault: 65 % of its sung time is on syllables over 1 s. Do the same for the blues.

Read first:
- `docs/research/2026-12-23-long-vowels-and-barks.md`; `docs/research/2026-12-21-umka-product-brief-for-lyrics.md`;
  `docs/research/2026-12-21-adversarial-lyrics-review.md` (what the critics will check);
- `docs/research/2026-12-20-composing-process-handbook.md`, *Blues*; the `BLUES` profile in `scripts/music_spec/styles.py`;
- the worked example, `exp_output/fundamentals_acceptance/jazz_rewrite/`: `rhythm.md`, `report_v3.md`, `steps/`,
  `check_rules.py`, `check_steps.py`, and its review findings in `review/round-1/merged.md`. Copy the method, not the
  rhythm: the two songs must not sound alike;
- `exp_output/fundamentals_acceptance/spike_blues_phrase/report.md`: a sung phrase of about 2 bars and a 2-bar fill keeps
  the words (0.81-0.87); the fills are empty with a voice-only guide, so this song gets a band guide;
- the old song, for format only: `data/song_spec/drafts/fundamentals/blues_ru_a1.lead`, `data/song_spec/lyrics/umka_blues.ru.txt`.

## Deliver, in this folder
- `rhythm.md`, then `umka_blues_v2.ru.txt`, `blues_ru_v2.lead` with compiled files, `steps/*.md` (format of the jazz steps,
  English and Russian), `check` outputs, `report.md`.
- One contrast for the theory playground: `blues_ru_v2_straight4.lead`, or another single-decision contrast that suits a
  blues better (for example without blue notes), same words, that a beginner would hear at once. Say which and why.

## The song
- Twelve-bar AAB, three stanzas, 4/4 shuffle, key and tempo your choice between 70 and 100 bpm. The second A line may vary
  slightly, as singers do.
- Call and response: each line is sung in about 2-2.5 bars and the band answers in the rest of its 4 bars. The answer
  must be the band's; do not leave written silence that no part fills. If the blues texture has nothing to say there,
  report what it lacks.
- First person, spoken, a little funny: a museum worker's complaint (remotes, flash drives, walking the halls, a kiosk
  frozen somewhere) and a turn in the answer line. Umka named once, in the last answer line.
- Blue notes used on purpose; real Russian speech; no word there only for the rhyme.

## Hard rules
- No syllable over 1.0 s, line-final at most 1.2 s; no lone short note between a rest and a note over 3 times its length;
  2-4 syllables per second inside a phrase; stressed syllables on strong beats or allowed pushes; range at most an octave
  and a third, nothing below E4 with `--tessitura 67`.
- No Blocker phrases like the jazz's convoy echo: read every line for unintended idioms.

## Check
As in the jazz: compile, staged validators, `score_spec`, `phrase_check`, hard rules in seconds. Known refusal: the
`rhythm` and `surface` validators want a sung note near every chord, so bar 4 of a fill is refused. Record it and go on;
do not add notes to please it, and do not change `scripts/`. List exactly what the validators would have to allow.

## Rules
Time-box 1.5 h. progress.md after each deliverable. Do not touch `data/`, `scripts/` or other folders. No subagents. Commit
with `git add -- <paths>` then `git commit -m ... -- <paths>` (never `git add -A` or `git stash`), message ending
`Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`; push. Return: the full lyric, tempo, syllable statistics,
checks, refusals, commit, files outside commits, doubts.
