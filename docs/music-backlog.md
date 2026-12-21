---
status: live
topic: music-generation
---

# Music pipeline backlog

Work we know about but have not started. Newest decisions live in `docs/research/_topics/music-generation.md`;
this file is the to-do list. Move an item to the topic index (and a dated doc) when it starts, and delete it here
when it is done.

## In progress

- **Russian covers keep our tune.** ACE covers of the Russian guides lose the melody (kappa 0.14–0.32, gate 0.5)
  while English covers keep it. Spike in `exp_output/ace_ru_cover/`. Evidence: `exp_output/final_v3/report.md`.
  Interim fix found: noised-guide start at step 2 of 8 (see the topic index); open: the alternative song's bridge
  words, and whether the take copies the guide's piano.

## Styles and meter

- **Jazz style profile.** Asked 2026-12-21: will the weak beats be handled in jazz? Not today.
  - Beat weights are hard-coded (`scripts/music_spec/spec.py` `metric_weight`, `staged.py` `weight`): beat 1
    strongest, beat 3 next, 2 and 4 weak. The `Style` profile does not own them.
  - **Pushes:** a stressed syllable sung up to an eighth before a strong beat and held over it should count as on
    that beat. Today it fails `stress_on_beat` (0.8) and is scored as syncopation in `score_spec.py`.
  - **Swing:** eighth pairs long-short. Durations are straight in the spec and in the guide render
    (`scripts/music_symbolic`); needs a swing ratio at render time.
  - **Backbeat:** accents on 2 and 4 belong to the accompaniment, not the words. The guide's steady
    accompaniment (`scripts/music_symbolic/accomp.py`) has none.
  - Plus the constants the handbook already lists as not in the profile (M8 in
    `docs/research/2026-12-20-composing-process-handbook.md`, *Known gaps*): step sizes, gap-fill return,
    held line end, beat window, "start on I", the major/minor degree tables, `similar_lines` thresholds; and a
    jazz handbook section (how its chords are built and resolve; `stable_extensions` 9th and 13th).
  - ACE swings when the caption asks, but in cover mode it follows the guide's timing, so the guide must swing.
  - Estimate: about a day with tests. Do it when a jazz song is actually wanted.
- **Wyschnegradsky quarter-tone branch.** Research: `docs/research/sources/2026-12-20-music-theory/report.md`,
  design table in `docs/research/2026-12-20-music-studio-pipeline-design-v2.md` (*The microtonal branch*).
  - Symbolic route: about a day. Spec in cents (decimal `alter` or a cents sidecar); piano as two sfizz channels a
    quarter-tone apart (his own two-piano method); vocal via OpenUtau per-note `tuning` cents (the pitch
    predictor may snap to semitones); checks on a cents grid; Manual of Quarter-Tone Harmony as an
    interval-naming table.
  - **The ACE route is the open question:** ACE-Step was trained on 12-tone music and cover mode passes the
    melody as 5 Hz codes, so quarter-tones will probably be pulled to the nearest semitone. Measure f0 deviation
    in cents on a cover of a quarter-tone guide before planning more.
  - The real risk is aesthetic (it can sound out of tune), not technical.

## Sound

- **Openings start quiet and thin** (provisional start-level gate fails on most main-song takes, −4 to −6 dB).
- **Lower voice:** ACE holds this voice at F#4–G4 whatever the guide. Needs a lower-voiced timbre reference
  recording, or the symbolic route.
- **Metallic ringing on E4 guides** in English covers (14 dB, gate 12); a G4 guide fixes it for the main song only.

## Words

- **English stress control:** untested; the stress study's English lines were garbled.
- **Alternative-song hook lines:** 1-bar hooks are flagged as fragments; the 2-bar draft `v3b_en_c3` is untested.

## Measurement

- **More ratings for the harness gates:** the provisional gates (RU recall, start level, trailing silence,
  register, buzz, clicks) need listener ratings to be validated. Grading packs:
  `exp_output/song_spec/listening/final-v3-2026-12-21/` and the Russian MP3 set in
  `exp_output/music_symbolic/finals/mp3_ru/`.

## Symbolic route

- **Clicks in three synthetic-voice masters** (en_s5, ru_S3, ru_s5_awata) fail the click gate; they are guides only.
- **A second review of the v2 fix code** (low priority).
