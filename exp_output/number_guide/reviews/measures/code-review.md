# Code review: repaired measures, line rule, guide length (2026-12-24)

Reviewed against `docs/research/2026-12-24-measure-repair.md`. "Ran" means a probe in this folder shows it. `gates.py`, the calibration result and `calibrate_realigned.py` appeared while I was reviewing; I read them, but reviewed them only where noted. No repo file was changed.

## Findings, most serious first

### Important: the Russian sound rule ignores soft and hard consonants
- **Where:** `scripts/music_eval/sounds.py:19-20` (`STRESSED`, `REDUCED`), used in `_ru`.
- **What:** я = а, ю = у, ё = о, and stressed е may be ё, so it also equals о. The softness these letters give the consonant before them is dropped.
- **Ran (`probe_ru.txt`), all called "same sound":** лук/люк, рад/ряд, мать/мять, нос/нёс, лес/лос, мел/мол, вол/вёл, свет/свод, рада/ряда.
- **Not seen in the 48 real rounding takes.** Any new lyric can hit it.
- **Fix:** keep softness in the vowel (separate symbols for я ё ю; е = {э-like, ё}), and drop the distinction after ж ш ц ч щ and й. A prototype (`probe_fix.py`) removes all the pairs I ran through it (лук/люк, рад/ряд, мать/мять, нос/нёс, лес/лос, тот/тёт), keeps «флешки/флэшки», and keeps every current rescue in the real takes.

### Important: unstressed я equals е and и at the end of a word
- **Where:** `sounds.py:20`, `"я": "ia"`.
- **Ran, called the same:** неделя/недели, песня/песни, история/истории, поля/поле, моря/море. The document's own test says another ending can be heard (рада/рады).
- **Fix:** final unstressed я only "a"-like (soft), elsewhere only "i". Same prototype.

### Important: a piece of a longer, different word is credited
- **Where:** `sounds.py:151-155`. A match in the middle of a heard word is accepted when one neighbouring sound also matches; the other sounds of that heard word are not checked.
- **Ran, in the real blues takes (`probe_places.txt`):**
  - «не [тот] нажал» credited from «ни один [метод] нажал» (base_s2, Whisper);
  - «[орёт]» credited from «обрарет», «оврарет», «прорет» (3 takes).
- «метод» does not sound like «не тот», so by the document's rule this must be fixed or the rule dropped.
- **Fix:** accept only if every sound of the heard word(s) the piece lies in is matched too. In the prototype this removes exactly these four, plus 5 of 47 «а» and 2 of 29 «киоск» (such as «киосках»). «экраны», «витрина рада», «будит» and «динозавр» all stay.

### Important: the gate has no floor on how many notes were readable
- **Where:** `pitch.py` `note_hits`; `gates.py` `melody_notes` (added during the review).
- **Ran (`probe_misc.txt`):** a voice that sings 3 of 36 notes and is then silent gets `notes_right` 1.0 and passes. Kappa for it is -0.04, so the old gate failed it.
- **Fix:** also gate `notes_readable`. The accepted takes have 0.967 or more; the lowest rounding take I scored has 0.959; the K = 0 covers have 0.84 to 0.91, two K = 1 covers 0.906 and 0.918. A new threshold needs its own rule, since the document fixes only 0.75.

### Important to report: three of four K = 0 covers pass
- **Read in `calibration.json`, and repeated in `probe_notes_part2.txt`:** 0.755, 0.788, 0.806 pass; 0.600 fails. The document says the tune was lost in these. By the rule they do not decide, but either the gate misses a lost tune or that description is wrong. An ear should settle it.

### Minor: one heard word can be counted twice
- **Where:** `sounds.py:130, 160-169`. `word_recall` matches words without regard to place; the sound match is by place; nothing stops both using one heard word. `exact_at` is filled and never used.
- **Ran:** «б+у-дит д+ом / б+у-дет м+ир» heard «будет дом мир» gives 1.0; one word is missing. Also «вот пл+од и пл+от» heard «вот плот и» gives 1.0.
- **Fix:** give each heard word to one lyric word: exact matches by place first (what `exact_at` seems meant for), and a sound match only on heard words still free.

### Minor: a stress the listener would hear is not checked
- **Where:** `sounds.py:139`: any vowel of a heard word may be stressed.
- **Ran:** «ношу́» is credited from «нашу» in 7 real blues takes. As ordinary words they are stressed differently (но-ш+у, н+а-шу). It may be right for singing, but it needs a ruling, because the document asks for every rescue to be judged.

### Minor: unmarked one-vowel words are always "unstressed"
- **Where:** `sounds.py:97`. This follows our lyric format, but `marked or lines` also accepts plain lyrics.
- **Ran:** without '+', дом/дам, год/гад, стол/стал, сад/сод are the same.
- **Fix:** if a lyric has no '+' at all, treat stressed and unstressed readings as unknown and report no Russian rescues for vowel differences, or none at all.

### Minor: missed rescues with «что»
- **Where:** `sounds.py:35`. The cluster is skipped when the stress lies inside it.
- **Ran:** «чт+о» / «што» and «чт+о-то» / «что то» are not rescued, while «кт+о-то» / «кто то» is. Also «нечто» is turned into «нешто», because «что» is replaced inside any word.
- **Fix:** replace «что» only at the start of a word, and shift the stress index instead of skipping.

### Minor: English merges the endings -ers and -es
- **Where:** `sounds.py:83` puts ER0 with AH0 and IH0.
- **Ran (`probe_en.txt`):** dancers/dances, losers/loses, pages/pagers, rangers/ranges count as the same. In the real English takes the rule rescued one word in 16: «in it» written «knit».
- **Fix:** keep ER0 = AH0 only at the end of a word, or drop it.

### Minor: calibration, points 3 and 4 are weaker than they read
- **Where:** `calibrate_notes.py:18-20`.
- Point 3's shuffles keep the time shift and key found with the right score. I let the bench find them again: the highest was 0.333, against 0.310 fixed (64 takes, 10 shuffles each). The conclusion holds. `calibrate_realigned.py` now does the same and also reports 0.333.
- Point 4 is almost settled by arithmetic: moving 30 % of the notes leaves about 0.7 times the score, at most about 0.70. It says little about sensitivity. The calibration's own medians show the limit: with 20 % moved the K = 2 covers still pass (0.756), and with 10 % moved most groups do. Write that beside the gate.
- Point 4 takes the median of 5 draws per take. In my 10 single draws per take, 4 of 64 takes had one draw that still passed.
- Line 16 drops a take whose file is missing without a message. All 68 were present this time.
- Point 1 repeats the pitch reading only; the separated voice comes from a cache.

### Minor: tests that cannot catch the fault they name
- `test_pitch_reader_adds_no_noise` tests `no_dither()`, not that `f0_track` uses it. Removing the `with` in `f0_track` leaves it green (read, not run).
- `test_guide_length_is_whole_codes_and_tokens` tests `whole_length`, not that `main()` uses it (read).
- Nothing tests that `evaluate` passes the marked lyric lines through (read).
- No Russian test has a soft/hard pair, a я-ending, a piece of another word, or one heard word for two lyric words.
- The first version of the "old results" gate test could not fail; it has since been replaced.

### Minor: the lists do not reach the ear
- **Where:** `evaluate.py` `summary_md`. The document says the list is printed for the ear; `lost_words` and `same_sound_words` are only in the JSON (read).

## Checked, no defect found

- **Old numbers.** `word_recall` recomputed on all stored rounding hypotheses equals the stored value, and the words from marked lines equal those from `lyric_lines`. On one synthetic pitch line, every `melody` key from before the change is identical to the HEAD version. Kappa and register on real audio can still move, because the noise is gone; that is intended.
- **Sound rule edge cases:** empty lyrics, nothing heard, punctuation only, digits and Latin words do not crash.
- **Line rule:** ran on all stored builds and on a song with no vocal, no crash. Every line of the known bad blues warns (16 s, 0.7 notes per second). The v3 songs get 1 to 3 warnings at 0.96. Meter does not matter: onsets are in quarters and the spec has one tempo (read).
- **Guide length:** 1920 samples and the centred cut match ComfyUI's `sd.py`. `make_guides.py`, which writes the `_full` guides, keeps the length (read). The 2 s fade now ends up to 0.4 s later, so the tail is slightly longer music, not only added silence (read).
- **Calibration:** blues is scored against jazz and the rest against blues, so no take meets its own song.
- **Tests:** `tests/music_eval` 61 passed (CPU); `tests/music_symbolic` 390 passed, 3 deselected.

## Files here

`probe_ru.py/.txt`, `probe_real.py/.txt`, `probe_places.py/.txt`, `probe_en.py/.txt`, `probe_fix.py/.txt` (prototype of the fixes), `probe_notes.py` with `probe_notes_part1.txt` (44 rounding takes; that run hit my time limit) and `probe_notes_part2.txt` (the other 4 and the older covers; the script's file list was narrowed for it), `probe_misc.py/.txt`, `probe_lines.py/.txt`, `progress.md`.
