# final_v3: the Umka songs on the new lyrics, ACE-Step 1.5 steered by our score

Four songs, made from two lyric versions in two languages:

- main «Умка светит для тебя» / "Umka keeps the light for you": `data/song_spec/lyrics/umka.v3.{en,ru}.txt`;
- alternative «Умка, я здесь» / "Umka, I'm here": `umka.v3b.{en,ru}.txt`.

Each song exists both as a plain ACE-Step render and as an ACE "cover" of our own sung guide. The harness
(music_eval v1.4) measured everything, and the picks are in a blind listening pack. The log is `progress.md`, and
the review findings are in `review/`.

## Outcome in short

- **The composer** produced drafts for all four songs, and every draft passes the score gates.
  - The main song shares one melody across EN and RU (`v3_en_c1f` / `v3_ru_s1`): the same harmony and all 24 pitch
    lines, with 14 of 24 rhythms equal.
  - The alternative song also shares one melody (`v3b_en_r1f` / `v3b_ru_c1f`): the same harmony and pitches, with
    18 of 24 rhythms equal.
- **No take passes every quality gate.** That holds for all 317 takes measured. What fails most is the opening.
  The main song starts quieter than the provisional start-level gate (−4 dB): ACE renders the first 30–40 s
  sparsely. It still opens much better than the older ACE reference, whose first vocal came at 40–45 s; the picks
  sing within 4–14 s.
- **The cover method works for English and does not yet work for Russian.**
  - English: the EN cover picks follow our melody, with kappa 0.68 and 0.51 against the validated gate of 0.5,
    and 0.76 and 0.69 when measured against the breath-free score. They keep the words (recall 0.86–0.91) and have
    no gaps over 2.4 s.
  - Russian: the RU covers hold the words only partly (recall 0.70–0.81) and do not follow the melody (kappa
    0.14–0.32 on every guide, strength and caption tried). For RU, the plain ACE takes are the stronger ones by the
    harness.
- **Voice height:** the picks sing at a median of F#4–G4 (MIDI 66–67) in both modes. ACE does not sing this voice
  lower than about F#4, whatever the guide. An E4 guide makes it re-pitch the tune, which costs melody and adds
  metallic ringing. The one exception is the alternative EN cover, which stays at E4 (64.1) but rings (14.4 dB).

## Decisions and reasons

- **Lyrics into the composer.**
  - `staged_run.py` got `--lyrics`, `--song`, `--drafts-dir`, `--out-dir` and `--reuse`. The song description it
    sends names no people.
  - Three composer bugs that only show up in 24-line songs were fixed, each with a regression test in
    `tests/music_spec/test_staged_v3.py`:
    - repeated sections got the chords of every block;
    - one melody was forced per section;
    - `ending()` treated an unpunctuated line as closing (`"" in ".!;"` is True).
  - The last bug alone stopped an EN melody from validating on the RU text.
- **One melody for both languages.** Each EN draft was given to the composer as the starting point for the RU text
  (`--reuse`). The composer kept what validated and repaired only rhythms, where the stress falls differently.
  - This worked for both versions; the result is shared harmony and pitches.
  - The independent RU draft `v3_ru_c1f` came out in 3/4 time. The symbolic build supports 4/4 only, so it was
    dropped.
- **Hook lines in the alternative song.** Hook lines are 1 bar long («Я здесь»). The phrase check flags all 6 of
  them as fragments. This comes from the lyric design and is not a melody fault.
  - `v3b_en_c3` gives the hook lines 2 bars. It finished too late to test and is kept in
    `data/song_spec/drafts/umka_v3b/`.
- **Duration rule for plain ACE:** 1 bar for a line of 5 syllables or fewer, otherwise 2, plus 8 s of intro and 6 s
  of outro. That gives 189 s for the main song (the same as the old rule) and 167 s for the alternative.
- **Guides.**
  - Each guide is the Awata dry vocal plus a steady synthetic accompaniment, rendered with
    `scripts/build_guide.sh` and `render_guides.py`.
  - The Pianist-Transformer performance stage was skipped. With a flat tempo the guide does not use it, and on the
    shared CPU it took over 15 min per song.
  - Awata's pronouncer disagreed with our stress marks on уже, темно, касанье and звонок. The build's `+` overrides
    were applied, as `builds/*/logs/vocal.json` shows.
  - Stress check (`results/stress_check_r2.out`): the stressed syllable gets the longest note in 100 % of words for
    v3 EN and RU, 93 % for v3b RU and 81 % for v3b EN (mo-ment ×2, o-pen, mu-se-um).
- **Lyrics for ACE:** RU covers use the acute-accent conversion; EN and all plain takes use plain text. This
  follows `exp_output/ace_stress/report.md`.
- **Cover strength 0.7–1.0.** 0.5 was dropped because it destroyed the words in the stress study. Across 0.7–1.0
  the strength changed little: medians moved by less than the seed noise.
- **Guide height (round 2).**
  - E4 guides gave EN kappa 0.31 and ringing 14 dB, which fails the 12 dB gate.
  - G4 guides (`_t67`) on the main EN song gave kappa 0.58–0.67 and ringing about 10 dB, but some seeds then drop
    the first lines. F#4 (`_t66`) sits between the two.
  - For RU and for the alternative EN song, G4 was worse, so their picks use the E4 guides.
- **Ringing remedies that did not help:**
  - the voice from a reference recording (ACE s115 vocal) left ringing at 13.7 dB and dropped kappa to 0.19;
  - a piano accompaniment from the build gave 15.0 dB;
  - no accompaniment gave 14.2 dB;
  - 30–50 cents of vibrato on the guide gave 11.6–13.6 dB, but kappa fell to 0.25–0.28.
- **The pick rule:**
  1. fewest failed validated gates (EN recall, kappa, gap, dead air, first vocal, decay, ringing);
  2. then no skipped or repeated line;
  3. then fewest failed provisional gates (RU recall, start level, buzz, clicks, trailing silence);
  4. then dit_score;
  5. then recall.

  The ranking is done within a song and mode (`scripts/tables.py`). SongEval and Audiobox were not used.
- **Drums:** one labelled drums take, for the main RU song only. There, a drums caption take ranked first among the
  plain takes (`umka_v3_ru_drums.flac`).

## Drafts

`results/drafts_table.md`: score_spec stage means, and phrase-check flags (`results/phrase_check_r*.json`).

| draft | pass | bars | text | melody | rhythm | harmony | phrase flags |
|---|---|---|---|---|---|---|---|
| v3_en_c1f (used) | True | 48 | 1.00 | 0.96 | 0.77 | 0.88 | 0/24 |
| v3_ru_s1 (used, shares v3_en_c1f melody) | True | 48 | 1.00 | 0.96 | 0.92 | 0.87 | 0/24 |
| v3_en_c2f | True | 56 | 1.00 | 0.92 | 0.67 | 0.76 | 0/24 (open last note) |
| v3_ru_s2 (shares v3_en_c2f) | True | 56 | 0.99 | 0.92 | 0.81 | 0.76 | – |
| v3_en_c3f | True | 48 | 1.00 | 0.95 | 0.64 | 0.93 | – |
| v3_ru_c1f (3/4, not buildable) | True | 56 | 1.00 | 0.96 | 0.77 | 0.87 | 0/24 |
| v3b_en_r1f (used) | True | 42 | 0.97 | 0.79 | 0.75 | 0.91 | 6/24 (hook lines) |
| v3b_ru_c1f (used, shares v3b_en_r1f) | True | 42 | 0.96 | 0.79 | 0.75 | 0.91 | 6/24 (hook lines) |
| v3b_en_c2f | True | 42 | 0.97 | 0.92 | 0.59 | 0.88 | 13/24 |
| v3b_en_s1 | True | 42 | 0.98 | 0.94 | 0.61 | 0.87 | – |
| v3b_ru_r1f | True | 42 | 0.96 | 0.94 | 0.60 | 0.87 | 16/24 |

## Guides

All guides are at 66 bpm, from Awata with a dry vocal, and each has a matching `*_score.mid` and a breath-free
`*_score_sung.mid`.

| guide | key | vocal median | first sung note | length |
|---|---|---|---|---|
| v3_en_c1 (lead identical to v3_en_c1f) | F | E4 (64) | 7.5 s | 194.7 s |
| v3_ru_s1 | F | E4 | 7.5 s | 194.7 s |
| v3b_en_r1f, v3b_ru_c1f | G | E4 | 4.1 s | 169.3 s |
| v3_en_c1f_t66 / _t67 | G / Ab | F#4 / G4 | 7.5 s | 194.7 s |
| v3_ru_s1_t67, v3b_*_t67 | Ab / Bb | G4 | 7.5 / 4.1 s | |
| variants on v3_en_c1: _acc-build, _acc-none, _vib30, _vib50 | | | | |

The intro is 2 bars in the v3 guides and 1 bar in the v3b guides. Breath notes pushed the v3 start back
(review round 2, M1); the guide audio was kept because the takes were already made from it.

The harness run on the EN guide itself (`results/guides_harness/`) gave kappa 0.77, recall 0.79 and ringing
11.1 dB.

## Sweep tables

A cell is a take tag without the seed. Each cell table shows medians. The take tables rank by the pick rule, top 8
per song and mode. Columns:

- `n`: takes;
- `quality pass`: takes passing every quality gate;
- `+content pass`: of those, takes also passing the content gates;
- `recall`, `kappa`, `gap s` (longest gap), `first s` (first vocal), `start dB` (start level);
- `late ms`: late decay;
- `ring dB`: ringing;
- `f0 MIDI`: median pitch;
- `dit`: dit_score.

The tables below are frozen copies, taken at writing time, of `results/cells.md` and `results/takes.md`.

| cell | n | quality pass | +content pass | med recall | med kappa | med gap s | med first s | med start dB | med late ms | med ring dB | med f0 MIDI | med dit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3_en_cover_capA_dry_g-v3_en_c1_acc-build_cs1.00_t-none | 4 | 0 | 0 | 0.87 | 0.44 | 3.6 | 7.4 | -3.9 | 262 | 15.0 | 65.0 | 0.077 |
| v3_en_cover_capA_dry_g-v3_en_c1_acc-none_cs1.00_t-none | 4 | 0 | 0 | 0.86 | 0.36 | 3.6 | 7.5 | -4.1 | 409 | 14.2 | 64.9 | 0.083 |
| v3_en_cover_capA_dry_g-v3_en_c1_cs0.70_t-none | 4 | 0 | 0 | 0.88 | 0.30 | 2.9 | 7.5 | -4.3 | 264 | 14.1 | 66.1 | 0.084 |
| v3_en_cover_capA_dry_g-v3_en_c1_cs0.85_t-none | 4 | 0 | 0 | 0.89 | 0.35 | 2.9 | 7.5 | -4.0 | 227 | 14.1 | 66.0 | 0.085 |
| v3_en_cover_capA_dry_g-v3_en_c1_cs1.00_t-none | 4 | 0 | 0 | 0.91 | 0.31 | 2.8 | 7.5 | -3.9 | 228 | 14.1 | 66.0 | 0.085 |
| v3_en_cover_capA_dry_g-v3_en_c1_vib30_cs1.00_t-none | 4 | 0 | 0 | 0.84 | 0.28 | 5.1 | 7.5 | -4.7 | 180 | 13.6 | 66.8 | 0.092 |
| v3_en_cover_capA_dry_g-v3_en_c1_vib50_cs1.00_t-none | 4 | 0 | 0 | 0.79 | 0.25 | 5.2 | 7.6 | -4.7 | 152 | 11.6 | 66.0 | 0.077 |
| v3_en_cover_capA_dry_g-v3_en_c1f_t66_cs1.00_t-none | 4 | 0 | 0 | 0.81 | 0.46 | 1.7 | 7.1 | -4.5 | 180 | 8.6 | 66.2 | 0.077 |
| v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs0.85_t-none | 8 | 0 | 0 | 0.77 | 0.59 | 9.4 | 12.3 | -7.8 | 422 | 10.0 | 67.1 | 0.075 |
| v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs1.00_t-none | 8 | 0 | 0 | 0.75 | 0.58 | 9.4 | 12.3 | -7.7 | 344 | 9.9 | 67.1 | 0.080 |
| v3_en_cover_capA_dry_g-v3_en_c1f_t67_vib40_cs1.00_t-none | 4 | 0 | 0 | 0.80 | 0.18 | 3.3 | 9.8 | -7.0 | 233 | 7.0 | 66.3 | 0.081 |
| v3_en_cover_dry_g-v3_en_c1_cs0.70_t-none | 4 | 0 | 0 | 0.88 | 0.33 | 3.4 | 7.5 | -4.4 | 272 | 14.5 | 66.1 | 0.079 |
| v3_en_cover_dry_g-v3_en_c1_cs0.85_t-none | 4 | 0 | 0 | 0.87 | 0.33 | 3.4 | 7.5 | -4.3 | 272 | 14.5 | 66.1 | 0.081 |
| v3_en_cover_dry_g-v3_en_c1_cs0.85_t-umka_en_s115_vocals-dad944 | 4 | 0 | 0 | 0.87 | 0.19 | 3.5 | 7.5 | -4.0 | 292 | 13.7 | 66.8 | 0.080 |
| v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none | 4 | 0 | 0 | 0.88 | 0.32 | 3.4 | 7.5 | -4.0 | 201 | 14.4 | 66.0 | 0.081 |
| v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none_smoke | 1 | 0 | 0 | 0.88 | 0.35 | 3.4 | 7.5 | -4.5 | 252 | 15.0 | 65.0 | 0.073 |
| v3_en_cover_dry_g-v3_en_c1_cs1.00_t-umka_en_s115_vocals-dad944 | 4 | 0 | 0 | 0.89 | 0.34 | 3.4 | 7.5 | -3.8 | 258 | 13.5 | 66.8 | 0.078 |
| v3_en_cover_dry_g-v3_en_c1f_t67_cs0.85_t-none | 4 | 0 | 0 | 0.71 | 0.48 | 14.9 | 12.4 | -7.3 | 254 | 9.7 | 67.1 | 0.061 |
| v3_en_cover_dry_g-v3_en_c1f_t67_cs1.00_t-none | 8 | 0 | 0 | 0.74 | 0.58 | 8.6 | 12.4 | -7.6 | 319 | 9.7 | 67.1 | 0.076 |
| v3_en_plain_capA_dry_d189 | 8 | 0 | 0 | 0.81 | - | 3.9 | 22.4 | -8.5 | 257 | 8.3 | 66.2 | 0.082 |
| v3_en_plain_capB_dry_d189 | 4 | 0 | 0 | 0.77 | - | 6.4 | 3.4 | -7.4 | 224 | 9.4 | 68.2 | 0.088 |
| v3_en_plain_dry_low_d189 | 16 | 0 | 0 | 0.82 | - | 5.8 | 24.1 | -8.1 | 231 | 7.8 | 66.0 | 0.093 |
| v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs0.70_t-none | 4 | 0 | 0 | 0.76 | 0.15 | 6.1 | 7.9 | -4.5 | 272 | 11.9 | 67.0 | 0.049 |
| v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs0.85_t-none | 4 | 0 | 0 | 0.77 | 0.14 | 6.1 | 7.8 | -4.5 | 256 | 11.6 | 67.0 | 0.051 |
| v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs1.00_t-none | 4 | 0 | 0 | 0.76 | 0.14 | 5.9 | 7.6 | -4.4 | 309 | 11.9 | 67.0 | 0.052 |
| v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_t67_cs0.85_t-none | 4 | 0 | 0 | 0.47 | 0.34 | 25.3 | 12.0 | -6.7 | 418 | 10.7 | 67.5 | 0.045 |
| v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_t67_cs1.00_t-none | 4 | 0 | 0 | 0.48 | 0.33 | 25.3 | 12.0 | -6.8 | 475 | 10.3 | 67.5 | 0.044 |
| v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.70_t-none | 4 | 0 | 0 | 0.74 | 0.15 | 6.0 | 8.5 | -4.6 | 294 | 11.1 | 66.9 | 0.048 |
| v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.85_t-none | 4 | 0 | 0 | 0.71 | 0.17 | 5.7 | 8.5 | -4.7 | 395 | 10.7 | 66.8 | 0.051 |
| v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs1.00_t-none | 4 | 0 | 0 | 0.71 | 0.20 | 5.6 | 8.3 | -4.7 | 415 | 10.3 | 66.9 | 0.051 |
| v3_ru_cover_dry_l-acute_g-v3_ru_s1_t67_cs0.85_t-none | 4 | 0 | 0 | 0.47 | 0.30 | 28.2 | 12.0 | -6.2 | 281 | 10.7 | 67.3 | 0.039 |
| v3_ru_cover_dry_l-acute_g-v3_ru_s1_t67_cs1.00_t-none | 4 | 0 | 0 | 0.48 | 0.29 | 28.2 | 12.0 | -6.3 | 388 | 10.5 | 67.3 | 0.040 |
| v3_ru_plain_capA_dry_d189 | 16 | 0 | 0 | 0.86 | - | 6.0 | 15.8 | -7.8 | 217 | 9.3 | 66.2 | 0.087 |
| v3_ru_plain_capB_dry_d189 | 4 | 0 | 0 | 0.84 | - | 4.0 | 14.5 | -10.2 | 178 | 8.6 | 67.8 | 0.082 |
| v3_ru_plain_dry_low_d189 | 8 | 0 | 0 | 0.76 | - | 7.8 | 23.5 | -7.9 | 254 | 10.6 | 67.0 | 0.067 |
| v3b_en_cover_capA_dry_g-v3b_en_r1f_cs0.70_t-none | 4 | 0 | 0 | 0.81 | 0.41 | 3.1 | 5.1 | -3.6 | 197 | 14.5 | 64.2 | 0.089 |
| v3b_en_cover_capA_dry_g-v3b_en_r1f_cs0.85_t-none | 4 | 0 | 0 | 0.82 | 0.40 | 3.0 | 5.1 | -3.7 | 200 | 14.4 | 64.2 | 0.089 |
| v3b_en_cover_capA_dry_g-v3b_en_r1f_cs1.00_t-none | 4 | 0 | 0 | 0.80 | 0.39 | 3.0 | 5.1 | -3.5 | 161 | 13.8 | 64.1 | 0.090 |
| v3b_en_cover_capA_dry_g-v3b_en_r1f_t67_cs0.85_t-none | 4 | 0 | 0 | 0.82 | 0.29 | 2.9 | 5.3 | -4.1 | 166 | 11.1 | 67.2 | 0.111 |
| v3b_en_cover_capA_dry_g-v3b_en_r1f_t67_cs1.00_t-none | 4 | 0 | 0 | 0.81 | 0.26 | 2.8 | 5.3 | -4.0 | 117 | 11.0 | 67.2 | 0.109 |
| v3b_en_cover_dry_g-v3b_en_r1f_cs0.70_t-none | 4 | 0 | 0 | 0.82 | 0.43 | 3.0 | 5.1 | -3.5 | 195 | 13.1 | 65.9 | 0.088 |
| v3b_en_cover_dry_g-v3b_en_r1f_cs0.85_t-none | 4 | 0 | 0 | 0.82 | 0.43 | 3.0 | 5.1 | -3.5 | 180 | 13.5 | 65.8 | 0.090 |
| v3b_en_cover_dry_g-v3b_en_r1f_cs1.00_t-none | 4 | 0 | 0 | 0.83 | 0.43 | 3.0 | 5.1 | -3.5 | 155 | 13.0 | 65.2 | 0.091 |
| v3b_en_cover_dry_g-v3b_en_r1f_t67_cs0.85_t-none | 4 | 0 | 0 | 0.82 | 0.29 | 2.8 | 5.3 | -4.4 | 222 | 11.0 | 67.2 | 0.100 |
| v3b_en_cover_dry_g-v3b_en_r1f_t67_cs1.00_t-none | 4 | 0 | 0 | 0.82 | 0.26 | 2.8 | 5.3 | -4.2 | 207 | 11.1 | 67.1 | 0.106 |
| v3b_en_plain_capA_dry_d167 | 8 | 0 | 0 | 0.62 | - | 9.3 | 24.7 | -8.3 | 231 | 11.7 | 66.2 | 0.093 |
| v3b_en_plain_capB_dry_d167 | 4 | 0 | 0 | 0.87 | - | 3.5 | 16.9 | -7.1 | 216 | 9.8 | 67.1 | 0.123 |
| v3b_en_plain_dry_low_d167 | 16 | 1 | 0 | 0.82 | - | 5.9 | 18.6 | -8.0 | 220 | 9.5 | 67.2 | 0.092 |
| v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs0.70_t-none | 4 | 0 | 0 | 0.72 | 0.22 | 6.8 | 3.9 | -3.1 | 186 | 11.8 | 66.1 | 0.045 |
| v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs0.85_t-none | 4 | 0 | 0 | 0.72 | 0.24 | 7.8 | 4.0 | -3.2 | 206 | 11.8 | 66.1 | 0.044 |
| v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs1.00_t-none | 4 | 0 | 0 | 0.72 | 0.25 | 7.8 | 3.8 | -3.0 | 190 | 11.5 | 66.1 | 0.043 |
| v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_t67_cs0.85_t-none | 4 | 0 | 0 | 0.62 | 0.19 | 4.8 | 16.9 | -6.4 | 504 | 12.1 | 67.4 | 0.045 |
| v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_t67_cs1.00_t-none | 4 | 0 | 0 | 0.62 | 0.17 | 4.7 | 16.9 | -6.3 | 616 | 11.6 | 67.2 | 0.047 |
| v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs0.70_t-none | 4 | 0 | 0 | 0.70 | 0.25 | 10.6 | 4.0 | -3.0 | 75 | 11.4 | 66.1 | 0.048 |
| v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs0.85_t-none | 4 | 0 | 0 | 0.70 | 0.25 | 7.9 | 4.0 | -3.0 | 142 | 11.6 | 66.1 | 0.047 |
| v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs1.00_t-none | 4 | 0 | 0 | 0.71 | 0.27 | 7.9 | 4.0 | -2.7 | 208 | 11.6 | 66.0 | 0.047 |
| v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_t67_cs0.85_t-none | 4 | 0 | 0 | 0.59 | 0.14 | 4.8 | 20.5 | -6.5 | 359 | 11.5 | 67.6 | 0.044 |
| v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_t67_cs1.00_t-none | 4 | 0 | 0 | 0.62 | 0.14 | 4.6 | 20.5 | -6.4 | 218 | 11.1 | 67.6 | 0.048 |
| v3b_ru_plain_capA_dry_d167 | 16 | 0 | 0 | 0.84 | - | 4.3 | 16.0 | -6.4 | 252 | 8.2 | 67.4 | 0.079 |
| v3b_ru_plain_capB_dry_d167 | 4 | 0 | 0 | 0.74 | - | 4.0 | 23.4 | -10.1 | 273 | 9.4 | 67.1 | 0.087 |
| v3b_ru_plain_dry_low_d167 | 8 | 0 | 0 | 0.84 | - | 4.6 | 17.5 | -6.3 | 297 | 9.2 | 66.2 | 0.075 |

| song | rank | take | failed quality | content | recall | kappa | gap | first | start dB | late ms | ring | f0 | dit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3_en_cover | 1 | v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs0.85_t-none_s2 | start_level | - | 0.86 | 0.68 | 1.9 | 7.7 | -6.0 | 232 | 9.5 | 67.0 | 0.103 |
| v3_en_cover | 2 | v3_en_cover_capA_dry_g-v3_en_c1f_t66_cs1.00_t-none_s1 | metallic_buzz | - | 0.80 | 0.54 | 1.7 | 7.1 | -4.0 | 175 | 9.8 | 66.1 | 0.081 |
| v3_en_cover | 3 | v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs1.00_t-none_s2 | start_level | no_skipped_line | 0.84 | 0.71 | 1.9 | 7.7 | -5.8 | 220 | 8.9 | 67.0 | 0.107 |
| v3_en_cover | 4 | v3_en_cover_dry_g-v3_en_c1f_t67_cs1.00_t-none_s2 | start_level | no_skipped_line | 0.85 | 0.67 | 1.9 | 7.8 | -6.2 | 240 | 9.5 | 67.0 | 0.096 |
| v3_en_cover | 5 | v3_en_cover_capA_dry_g-v3_en_c1f_t66_cs1.00_t-none_s2 | melody_shape,start_level | - | 0.87 | 0.39 | 1.8 | 7.2 | -4.3 | 200 | 8.9 | 66.2 | 0.080 |
| v3_en_cover | 6 | v3_en_cover_capA_dry_g-v3_en_c1f_t67_vib40_cs1.00_t-none_s2 | melody_shape,start_level,metallic_buzz | - | 0.87 | 0.16 | 1.5 | 7.8 | -7.2 | 202 | 5.3 | 67.3 | 0.097 |
| v3_en_cover | 7 | v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs1.00_t-none_s4 | first_vocal,start_level | no_skipped_line | 0.89 | 0.71 | 2.0 | 15.0 | -8.1 | 364 | 11.2 | 67.0 | 0.105 |
| v3_en_cover | 8 | v3_en_cover_capA_dry_g-v3_en_c1_vib30_cs1.00_t-none_s2 | melody_shape,start_level | no_skipped_line | 0.80 | 0.29 | 7.2 | 7.5 | -4.7 | 155 | 11.6 | 66.8 | 0.095 |
| v3_en_plain | 1 | v3_en_plain_dry_low_d189_s110 | trailing_silence,start_level | - | 0.91 | - | 4.0 | 11.2 | -4.4 | 135 | 10.6 | 65.9 | 0.097 |
| v3_en_plain | 2 | v3_en_plain_capB_dry_d189_s104 | start_level,metallic_buzz | - | 0.83 | - | 6.4 | 0.2 | -7.4 | 182 | 8.6 | 68.4 | 0.094 |
| v3_en_plain | 3 | v3_en_plain_capB_dry_d189_s102 | trailing_silence,start_level | no_skipped_line | 0.77 | - | 0.8 | 0.5 | -5.4 | 234 | 10.3 | 68.9 | 0.118 |
| v3_en_plain | 4 | v3_en_plain_dry_low_d189_s113 | trailing_silence,start_level | no_skipped_line | 0.82 | - | 5.8 | 4.4 | -7.6 | 329 | 6.8 | 68.0 | 0.102 |
| v3_en_plain | 5 | v3_en_plain_dry_low_d189_s104 | first_vocal,start_level | - | 0.91 | - | 6.0 | 23.5 | -7.4 | 264 | 8.7 | 66.0 | 0.098 |
| v3_en_plain | 6 | v3_en_plain_dry_low_d189_s115 | first_vocal,start_level | - | 0.92 | - | 3.4 | 31.6 | -7.7 | 212 | 7.6 | 66.0 | 0.098 |
| v3_en_plain | 7 | v3_en_plain_capA_dry_d189_s105 | trailing_silence,first_vocal,start_level | - | 0.89 | - | 3.9 | 38.8 | -13.1 | 127 | 8.6 | 66.1 | 0.124 |
| v3_en_plain | 8 | v3_en_plain_dry_low_d189_s103 | trailing_silence,first_vocal,start_level | - | 0.87 | - | 4.5 | 18.6 | -5.2 | 175 | 7.9 | 65.1 | 0.111 |
| v3_ru_cover | 1 | v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs1.00_t-none_s4 | melody_shape,start_level,clicks | - | 0.81 | 0.22 | 4.7 | 7.7 | -4.3 | 307 | 8.8 | 66.4 | 0.070 |
| v3_ru_cover | 2 | v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs0.85_t-none_s4 | melody_shape,start_level,clicks | - | 0.84 | 0.23 | 4.7 | 7.8 | -4.3 | 220 | 8.9 | 66.5 | 0.066 |
| v3_ru_cover | 3 | v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.85_t-none_s4 | melody_shape,start_level,clicks | no_skipped_line | 0.72 | 0.17 | 7.6 | 9.1 | -4.8 | 322 | 9.6 | 66.7 | 0.055 |
| v3_ru_cover | 4 | v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.70_t-none_s4 | melody_shape,start_level,clicks | no_skipped_line | 0.74 | 0.15 | 7.3 | 9.1 | -4.6 | 274 | 10.1 | 66.8 | 0.052 |
| v3_ru_cover | 5 | v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_cs0.70_t-none_s4 | melody_shape,start_level,reverb_late | - | 0.84 | 0.24 | 4.7 | 7.8 | -4.3 | 514 | 9.4 | 66.7 | 0.066 |
| v3_ru_cover | 6 | v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.85_t-none_s3 | melody_shape,start_level,reverb_late | - | 0.67 | 0.01 | 3.8 | 7.8 | -4.6 | 474 | 11.8 | 67.1 | 0.048 |
| v3_ru_cover | 7 | v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.70_t-none_s3 | melody_shape,start_level,metallic_ringing | - | 0.74 | -0.08 | 3.9 | 7.9 | -4.7 | 314 | 12.4 | 67.1 | 0.044 |
| v3_ru_cover | 8 | v3_ru_cover_dry_l-acute_g-v3_ru_s1_cs0.85_t-none_s2 | melody_shape,reverb_late | no_skipped_line | 0.80 | 0.28 | 3.9 | 7.9 | -3.4 | 444 | 8.9 | 66.8 | 0.058 |
| v3_ru_plain | 1 | v3_ru_plain_capB_dry_d189_s103 | start_level | - | 0.86 | - | 2.7 | 13.6 | -6.7 | 337 | 11.4 | 67.7 | 0.080 |
| v3_ru_plain | 2 | v3_ru_plain_capA_dry_d189_s115 | start_level,metallic_buzz | - | 0.89 | - | 5.5 | 13.6 | -6.8 | 162 | 9.8 | 67.9 | 0.086 |
| v3_ru_plain | 3 | v3_ru_plain_capB_dry_d189_s102 | start_level | no_skipped_line | 0.82 | - | 3.9 | 9.7 | -7.2 | 190 | 9.9 | 67.9 | 0.078 |
| v3_ru_plain | 4 | v3_ru_plain_capA_dry_d189_s109 | start_level,clicks | no_skipped_line | 0.85 | - | 4.0 | 12.8 | -8.2 | 399 | 8.8 | 66.5 | 0.086 |
| v3_ru_plain | 5 | v3_ru_plain_capA_dry_d189_s107 | start_level,metallic_buzz | no_skipped_line | 0.89 | - | 3.9 | 14.8 | -7.8 | 152 | 8.7 | 66.2 | 0.077 |
| v3_ru_plain | 6 | v3_ru_plain_dry_low_d189_s108 | first_vocal,start_level | - | 0.83 | - | 4.2 | 22.8 | -7.3 | 294 | 10.9 | 66.0 | 0.099 |
| v3_ru_plain | 7 | v3_ru_plain_capA_dry_d189_s105 | first_vocal,start_level | - | 0.86 | - | 7.7 | 17.4 | -7.8 | 224 | 9.4 | 66.0 | 0.098 |
| v3_ru_plain | 8 | v3_ru_plain_capA_dry_d189_s106 | first_vocal,start_level | - | 0.89 | - | 4.0 | 15.8 | -7.8 | 180 | 11.0 | 66.1 | 0.085 |
| v3b_en_cover | 1 | v3b_en_cover_capA_dry_g-v3b_en_r1f_cs0.85_t-none_s2 | metallic_ringing | - | 0.91 | 0.51 | 2.4 | 4.1 | -3.1 | 185 | 14.4 | 64.1 | 0.112 |
| v3b_en_cover | 2 | v3b_en_cover_capA_dry_g-v3b_en_r1f_cs0.70_t-none_s2 | metallic_ringing | - | 0.91 | 0.50 | 2.3 | 4.0 | -3.1 | 204 | 14.4 | 64.1 | 0.108 |
| v3b_en_cover | 3 | v3b_en_cover_dry_g-v3b_en_r1f_cs0.85_t-none_s3 | melody_shape,clicks | - | 0.85 | 0.46 | 2.3 | 6.1 | -3.9 | 185 | 10.9 | 64.1 | 0.100 |
| v3b_en_cover | 4 | v3b_en_cover_dry_g-v3b_en_r1f_cs1.00_t-none_s3 | melody_shape,clicks | - | 0.86 | 0.45 | 2.2 | 6.1 | -4.0 | 165 | 10.8 | 64.1 | 0.097 |
| v3b_en_cover | 5 | v3b_en_cover_capA_dry_g-v3b_en_r1f_cs1.00_t-none_s3 | melody_shape,metallic_buzz,clicks | - | 0.84 | 0.39 | 2.1 | 6.1 | -4.0 | 204 | 10.0 | 64.1 | 0.094 |
| v3b_en_cover | 6 | v3b_en_cover_capA_dry_g-v3b_en_r1f_cs0.85_t-none_s3 | melody_shape,start_level,metallic_buzz,clicks | - | 0.85 | 0.41 | 2.2 | 6.1 | -4.2 | 252 | 10.4 | 64.1 | 0.095 |
| v3b_en_cover | 7 | v3b_en_cover_capA_dry_g-v3b_en_r1f_t67_cs1.00_t-none_s2 | melody_shape | no_skipped_line | 0.78 | 0.25 | 2.9 | 5.2 | -3.9 | 50 | 12.0 | 67.2 | 0.110 |
| v3b_en_cover | 8 | v3b_en_cover_capA_dry_g-v3b_en_r1f_t67_cs0.85_t-none_s3 | melody_shape,start_level | no_skipped_line | 0.86 | 0.36 | 2.8 | 5.4 | -4.2 | 234 | 11.8 | 67.1 | 0.118 |
| v3b_en_plain | 1 | v3b_en_plain_dry_low_d167_s105 | - | no_skipped_line | 0.86 | - | 4.6 | 13.3 | -3.8 | 332 | 11.1 | 65.2 | 0.097 |
| v3b_en_plain | 2 | v3b_en_plain_dry_low_d167_s109 | first_vocal,start_level | - | 0.92 | - | 5.8 | 17.5 | -5.8 | 232 | 11.3 | 64.2 | 0.102 |
| v3b_en_plain | 3 | v3b_en_plain_capB_dry_d167_s101 | longest_vocal_gap,trailing_silence,start_level | - | 0.87 | - | 9.0 | 12.6 | -6.8 | 87 | 7.5 | 65.7 | 0.110 |
| v3b_en_plain | 4 | v3b_en_plain_capB_dry_d167_s103 | start_level,metallic_ringing | no_repeated_line | 0.87 | - | 2.7 | 13.6 | -7.3 | 319 | 12.0 | 66.1 | 0.117 |
| v3b_en_plain | 5 | v3b_en_plain_capB_dry_d167_s102 | first_vocal,start_level,metallic_buzz | no_skipped_line | 0.95 | - | 2.4 | 20.2 | -11.3 | 202 | 7.2 | 68.8 | 0.129 |
| v3b_en_plain | 6 | v3b_en_plain_dry_low_d167_s111 | dead_air,start_level,metallic_buzz | no_skipped_line | 0.91 | - | 5.9 | 11.4 | -5.5 | 254 | 7.9 | 67.9 | 0.126 |
| v3b_en_plain | 7 | v3b_en_plain_dry_low_d167_s101 | dead_air,first_vocal,start_level | - | 0.87 | - | 2.9 | 18.6 | -8.3 | 274 | 10.1 | 66.1 | 0.110 |
| v3b_en_plain | 8 | v3b_en_plain_dry_low_d167_s116 | dead_air,trailing_silence,first_vocal,start_level | - | 0.93 | - | 5.9 | 49.4 | -20.2 | 190 | 10.0 | 68.9 | 0.124 |
| v3b_ru_cover | 1 | v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs0.70_t-none_s3 | melody_shape | no_skipped_line | 0.70 | 0.32 | 2.5 | 4.0 | -3.5 | 192 | 11.1 | 66.0 | 0.050 |
| v3b_ru_cover | 2 | v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs1.00_t-none_s2 | melody_shape | no_skipped_line | 0.71 | 0.32 | 7.0 | 3.9 | -2.2 | 220 | 9.7 | 66.0 | 0.048 |
| v3b_ru_cover | 3 | v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs1.00_t-none_s2 | melody_shape | no_skipped_line | 0.71 | 0.30 | 6.9 | 3.6 | -1.9 | 80 | 10.1 | 66.0 | 0.048 |
| v3b_ru_cover | 4 | v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs0.85_t-none_s2 | melody_shape | no_skipped_line | 0.71 | 0.26 | 7.0 | 3.9 | -2.6 | 57 | 9.9 | 66.1 | 0.048 |
| v3b_ru_cover | 5 | v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs0.85_t-none_s2 | melody_shape | no_skipped_line | 0.72 | 0.24 | 6.9 | 4.0 | -2.0 | 185 | 10.6 | 66.1 | 0.047 |
| v3b_ru_cover | 6 | v3b_ru_cover_capA_dry_l-acute_g-v3b_ru_c1f_cs0.70_t-none_s2 | melody_shape | no_skipped_line | 0.72 | 0.22 | 5.7 | 3.6 | -1.9 | 70 | 10.9 | 66.1 | 0.047 |
| v3b_ru_cover | 7 | v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs1.00_t-none_s3 | melody_shape,metallic_buzz | no_skipped_line | 0.71 | 0.32 | 2.4 | 4.0 | -3.3 | 212 | 11.8 | 66.0 | 0.053 |
| v3b_ru_cover | 8 | v3b_ru_cover_dry_l-acute_g-v3b_ru_c1f_cs0.85_t-none_s3 | melody_shape,metallic_buzz | no_skipped_line | 0.70 | 0.31 | 2.4 | 4.0 | -3.4 | 237 | 11.4 | 66.0 | 0.052 |
| v3b_ru_plain | 1 | v3b_ru_plain_dry_low_d167_s103 | start_level,clicks | - | 0.89 | - | 6.3 | 12.6 | -9.9 | 210 | 6.4 | 66.1 | 0.085 |
| v3b_ru_plain | 2 | v3b_ru_plain_capA_dry_d167_s101 | clicks | no_skipped_line | 0.90 | - | 2.3 | 10.6 | -3.8 | 264 | 9.2 | 66.2 | 0.095 |
| v3b_ru_plain | 3 | v3b_ru_plain_dry_low_d167_s101 | start_level | no_skipped_line | 0.85 | - | 4.6 | 12.1 | -6.4 | 207 | 9.2 | 66.2 | 0.092 |
| v3b_ru_plain | 4 | v3b_ru_plain_capA_dry_d167_s115 | start_level,clicks | no_skipped_line | 0.85 | - | 4.0 | 13.9 | -5.6 | 309 | 7.6 | 68.0 | 0.074 |
| v3b_ru_plain | 5 | v3b_ru_plain_capA_dry_d167_s107 | intelligibility_ru,start_level | no_skipped_line | 0.51 | - | 5.8 | 14.8 | -5.8 | 249 | 6.5 | 65.9 | 0.052 |
| v3b_ru_plain | 6 | v3b_ru_plain_dry_low_d167_s107 | trailing_silence,start_level,reverb_late | - | 0.91 | - | 2.6 | 12.7 | -6.3 | 554 | 10.6 | 68.0 | 0.073 |
| v3b_ru_plain | 7 | v3b_ru_plain_capB_dry_d167_s104 | trailing_silence,first_vocal,start_level,clicks | - | 0.78 | - | 4.4 | 24.2 | -9.2 | 317 | 10.3 | 66.1 | 0.090 |
| v3b_ru_plain | 8 | v3b_ru_plain_capA_dry_d167_s114 | first_vocal,start_level | no_skipped_line | 0.90 | - | 4.6 | 15.9 | -6.1 | 359 | 6.5 | 66.1 | 0.086 |

## Harness scores: picks vs the older finals

Kappa in brackets is measured against the breath-free score MIDI. The older finals are the music_eval baseline:

- `ace_ref_*` is the earlier ACE reference (best of 16, verse and chorus);
- `ace_v2_*` are the plain ACE takes from the pause study;
- `symbolic_*` are the Awata/OpenUtau finals.

| take | recall | kappa | gap s | dead s | first s | start dB | decay ms | late ms | ring dB | f0 med | skipped | failed quality |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3_en cover | 0.86 | 0.68 (0.76) | 1.9 | 0.1 | 7.7 | -6.0 | 224 | 232 | 9.5 | 67.0 | 0 | start_level |
| v3_en plain | 0.91 | - | 4.0 | 0.0 | 11.2 | -4.4 | 240 | 135 | 10.6 | 65.9 | 0 | trailing_silence,start_level |
| v3_en runner_up | 0.80 | 0.54 (0.64) | 1.7 | 0.1 | 7.1 | -4.0 | 214 | 175 | 9.8 | 66.1 | 0 | metallic_buzz |
| v3_ru cover | 0.81 | 0.22 (0.25) | 4.7 | 1.1 | 7.7 | -4.3 | 267 | 307 | 8.8 | 66.4 | 0 | melody_shape,start_level,clicks |
| v3_ru plain | 0.89 | - | 5.5 | 0.3 | 13.6 | -6.8 | 130 | 162 | 9.8 | 67.9 | 0 | start_level,metallic_buzz |
| v3_ru drums | 0.86 | - | 2.7 | 1.4 | 13.6 | -6.7 | 195 | 337 | 11.4 | 67.7 | 0 | start_level |
| v3b_en cover | 0.91 | 0.51 (0.69) | 2.4 | 0.0 | 4.1 | -3.1 | 145 | 185 | 14.4 | 64.1 | 0 | metallic_ringing |
| v3b_en plain | 0.86 | - | 4.6 | 0.8 | 13.3 | -3.8 | 314 | 332 | 11.1 | 65.2 | 2 | - |
| v3b_en runner_up | 0.85 | 0.46 (0.66) | 2.3 | 0.1 | 6.1 | -3.9 | 217 | 185 | 10.9 | 64.1 | 0 | melody_shape,clicks |
| v3b_ru cover | 0.70 | 0.32 (0.47) | 2.5 | 0.0 | 4.0 | -3.5 | 192 | 192 | 11.1 | 66.0 | 7 | melody_shape |
| v3b_ru plain | 0.89 | - | 6.3 | 1.0 | 12.6 | -9.9 | 142 | 210 | 6.4 | 66.1 | 0 | start_level,clicks |
| v3b_ru runner_up | 0.71 | 0.32 (0.45) | 7.0 | 0.0 | 3.9 | -2.2 | 204 | 220 | 9.7 | 66.0 | 4 | melody_shape |
| older: ace_ref_en | 0.83 | - | 25.7 | 14.9 | 39.8 | -13.4 | 279 | 339 | 8.3 | 66.2 | 0 | longest_vocal_gap,dead_air,first_vocal,start_level |
| older: ace_ref_ru | 0.74 | - | 2.5 | 3.2 | 45.2 | -11.0 | 279 | 324 | 6.9 | 65.2 | 0 | dead_air,trailing_silence,first_vocal,start_level |
| older: ace_v2_66s_s105_alt | 0.60 | - | 3.3 | 0.8 | 14.3 | -5.3 | 227 | 369 | 10.7 | 67.9 | 1 | start_level |
| older: ace_v2_72s_s101 | 0.62 | - | 3.3 | 0.6 | 14.2 | -4.2 | 165 | 230 | 8.1 | 66.0 | 0 | start_level |
| older: ace_v2_72s_s102 | 0.91 | - | 1.7 | 0.0 | 13.5 | -4.9 | 102 | 115 | 7.9 | 67.9 | 0 | start_level |
| older: symbolic_en_S2 | 0.72 | 0.79 | 0.7 | 0.1 | 7.3 | -1.3 | 120 | 120 | 11.3 | 62.1 | 0 | metallic_buzz |
| older: symbolic_en_s5 | 0.52 | 0.82 | 1.8 | 0.0 | 13.5 | -1.8 | 65 | 90 | 15.0 | 64.1 | 2 | intelligibility_en,metallic_ringing,metallic_buzz |
| older: symbolic_ru_S3 | 0.72 | 0.70 | 0.4 | 0.8 | 7.8 | -1.2 | 60 | 60 | 13.5 | 64.0 | 1 | metallic_ringing,metallic_buzz |
| older: symbolic_ru_s5 | 0.58 | 0.80 | 2.8 | 0.0 | 29.1 | -3.8 | 25 | 50 | 12.0 | 64.0 | 1 | first_vocal,metallic_ringing,metallic_buzz |

What the comparison shows:

- **Against the older ACE takes:** the new picks start earlier (first vocal 4–14 s, against 40–45 s for the old
  ACE reference) and have no long gaps (at most 7 s, against 25.7 s).
- **Against the symbolic finals:** the symbolic finals keep the best melody (kappa 0.70–0.82) and the lowest
  voice, but their words are weaker (recall 0.52–0.72) and they ring or buzz. The EN cover picks keep the tune
  nearly as well as they do (0.76 breath-free) and have better words.

## Picks

`results/picks.json`. The files are in `exp_output/music_symbolic/finals/`.

| file | take | why |
|---|---|---|
| `umka_v3_en_cover.flac` | v3_en cover, G4 guide, capA_dry, cs 0.85, seed 2 | fails only start level (−6.0 dB); kappa 0.68 / 0.76; recall 0.86; ringing 9.5 |
| `umka_v3_en_plain.flac` | v3_en plain, dry_low, seed 110 | fails trailing silence and start level (−4.4); recall 0.91 |
| `umka_v3_en_runner_up.flac` | v3_en cover, F#4 guide, capA_dry, cs 1.0, seed 1 | fails only buzz; start −4.0; kappa 0.54 / 0.64; median 66.1 |
| `umka_v3_ru_cover.flac` | v3_ru cover, E4 guide, capA_dry, cs 1.0, seed 4 | melody gate fails (0.22); recall 0.81; the best RU cover |
| `umka_v3_ru_plain.flac` | v3_ru plain, capA_dry, seed 115 | start level and buzz; recall 0.89 |
| `umka_v3_ru_drums.flac` | v3_ru plain, capB_dry (drums), seed 103 | only start level; recall 0.86. **Drums take**, and the runner-up |
| `umka_v3b_en_cover.flac` | v3b_en cover, E4 guide, capA_dry, cs 0.85, seed 2 | fails only ringing (14.4); recall 0.91; kappa 0.51 / 0.69; sings at E4 |
| `umka_v3b_en_plain.flac` | v3b_en plain, dry_low, seed 105 | no quality failure, but 2 skipped lines (content gate) |
| `umka_v3b_en_runner_up.flac` | v3b_en cover, E4 guide, dry, cs 0.85, seed 3 | melody 0.46 / 0.66 and clicks; ringing 10.9 |
| `umka_v3b_ru_cover.flac` | v3b_ru cover, E4 guide, dry, cs 0.7, seed 3 | melody 0.32; recall 0.70; 7 lines flagged skipped (RU ASR, provisional) |
| `umka_v3b_ru_plain.flac` | v3b_ru plain, dry_low, seed 103 | start level (−9.9) and clicks; recall 0.89, nothing skipped |
| `umka_v3b_ru_runner_up.flac` | v3b_ru cover, E4 guide, dry, cs 1.0, seed 2 | melody 0.32; recall 0.71; 4 skipped |

**Expected best per song, by the harness:**

- main EN: the cover;
- main RU: plain or drums;
- alternative EN: the cover, or plain if the ringing bothers;
- alternative RU: plain.

The Russian covers are the weakest files.

## Listening pack and order

`exp_output/song_spec/listening/final-v3-2026-12-21/` holds 14 files: the 12 picks and 2 anchors (the earlier ACE
EN reference, and a deliberately reverberant degraded file). The key is in
`exp_output/song_spec/listening/_keys/final-v3-2026-12-21.json`, which is git-ignored.

1. Play the files in order, `L01` to `L14`; the order is already shuffled.
2. Use `exp_output/music_eval/listening_protocol.md` and fill in `ratings.csv`.
3. Before rating `melody` on a song, play its guide in `guides/` once.

Afterwards, run the harness on the same files to set the ratings against the metrics.

## Open points

- **Russian covers:** no strength, caption or guide height made ACE keep the RU tune.
  - Next things to try: a RU-voiced guide timbre reference, the "lengthen" stress mode on the skipped words, and
    the 2-bar hook draft `v3b_en_c3`.
- **Opening level of the main song:** it fails the provisional start-level gate in most takes. The captions
  already ask for a full texture from the first bar. The listening note "first 40 s too sparse" still applies, but it is now
  smaller: −4 to −6 dB, against −13 for the old reference.
- **Voice height:** ACE keeps this voice at about F#4–G4. A lower sung height would need a timbre reference with a
  lower voice, or the symbolic route.
