# Voices and recordings for the eight new lessons (2026-12-25)

- `scripts/prepare.py`, `build_voice.sh`, `jobs.txt`: 15 sung builds (CHiAKi) of the lesson versions, run as the user unit `lesson-voices`.
- `scripts/build_en.py`, `lyrics/scan.en.txt`: English words for the genre tune.
- `scripts/covers_en.sh`: rock, pop and bossa nova takes of the English genre tune, 8 seeds each. The Russian ones come from `../2026-12-25-genre-scan`.
- `texts/write_lessons.py`: first draft of the lesson texts. The files in `playground/public/lessons/` are the current ones.
- `reviews/`: reviews of the lessons and of the design for "Under the hood".
- `builds/`, `audio/`, `guides/`: not in git.

Design: `docs/superpowers/specs/2026-12-25-all-lessons-design.md`.

## English genre takes

`scripts/covers_en.sh`: rock, pop and bossa nova, seeds 1-8, the settings of the Russian genre scan. All 24 were made.
Scores: `results/harness/`, `results/genre_en.json`; compared by `scripts/pick_seed.py` and `scripts/genre_vs_average.py`.

- **Seed 1 is used for all three, as in Russian.** Words by the recogniser 0.84 / 0.87 / 1.00, notes right 0.90 in each.
  Most words it loses are "Umka", a name it hears badly. Against the average of the 24 takes the judge picks the right
  genre for all three.
- **The judge is weak.** By its plain scores it calls none of the rock takes rock, in Russian as in English. Whether a
  listener hears three genres is not confirmed; the lesson says so and offers "None sounds like rock".
- All takes fail the checks for trailing silence and metallic buzz. The band is silent before the first and after the last
  sung note, because the guide is a voice alone, so the lesson uses bars 2-18 only (`bars` in `lesson_song.json`).
  Seed 1 in Russian fails the same buzz check; its limit is an open question in the backlog.
