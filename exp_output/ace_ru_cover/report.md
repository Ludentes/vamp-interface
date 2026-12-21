# ace_ru_cover: making the ACE-Step 1.5 cover keep our melody in Russian

Spike, 2026-12-20/21. The goal was an RU cover of both Umka songs (main «Умка светит для тебя», alt «Умка, я
здесь») with melody kappa >= 0.5, RU recall >= 0.55 and no skipped lines. Harness: `scripts/music_eval` v1.4,
unchanged. Kappa is scored against the breath-free score MIDI. The log is `progress.md`. All audio is git-ignored
(`audio/`, `guides/*.flac`). Per-take settings and the full ComfyUI workflow are in `takes/<tag>.json`.

## Outcome in short

- **One setting solves it: start the sampler from the noised guide, not from pure noise.** This is upstream ACE's
  `cover_noise_strength`. Here it is `run_cover.py --noise-start 2`: KSamplerAdvanced on the guide latent, starting
  at step 2 of 8. Results on the full songs, 8 seeds each:
  - main song: kappa 0.22 -> **0.775** (0.74-0.86), recall 0.76 -> 0.83; GigaAM finds no skipped line in 7 of 8
    takes;
  - alt song: kappa 0.42 -> **0.796** (0.71-0.85), recall 0.72 -> 0.76. The bridge is now sung on our tune, but in
    most seeds GigaAM finds no words in it (see *Alt song bridge*). 2 of 16 alt K=2 takes have all 24 lines.
  - Both songs have takes that meet every success criterion (see *Picks to listen to*). One main-song take passes
    every quality gate, the first take in this project to do so.
- **Why RU failed: register, not language.** On the full song, ACE's Russian voice re-pitches every guide note
  below about E4 (A3 is sung as A4, C4 as F#4). Its English voice sings the same low notes at pitch. So the choruses
  (high) were followed and the verses and bridge (low) were not. The noised start fixes this: low notes are hit
  0.63-0.86 of the time, against 0.06-0.14 before.
- **Rejected:**
  - H1, phonetic conflict: a word-free guide removes the words, and the EN guide with RU text does worse;
  - H2, lyric form: plain, acute and lengthen are within seed noise;
  - H3, a timbre reference sung in Russian: no effect;
  - the low-voice caption and the ACE language tag "en": no effect;
  - G4 guides: they lose lines.

  H4 (a pitch-corrected natural-Russian guide) was not needed.
- **Copy check:** the noised start makes a take more similar to the guide. By the timbre proxy the voice is still
  not the Awata voice. Listening has to confirm that the synthetic accompaniment does not leak into the take (see
  *Copy check*).
- **Listener evidence, first listener** (liked `umka_v3b_ru_cover` and `umka_v3_ru_plain`):
  - `umka_v3b_ru_cover` keeps much more of our tune than its kappa says: 0.47 breath-free, with 12 of 24 lines at
    0.5 or more. Of its 7 "skipped" lines, 4 are real (the bridge). The other 3 are GigaAM misses on the hook
    «Умка, я здесь».
  - `umka_v3_ru_plain` is ACE's own tune (kappa 0.01).
- **Listener evidence, second listener** ("word endings swallowed" in the two alt covers; liked `umka_v3_ru_drums`):
  - What is lost is the final «т» of the line-final verbs: молчит, прилетит and заговорит are heard as молчи,
    прилети and заговори.
  - The plain alt take loses the same endings, so the cause is ACE's diction, not the cover method and not our
    rhythm.
  - K=2 does not remove it: about half the seeds are clean (see *Swallowed word endings*).

## Recommended production settings for RU covers

- **Guide:** the E4 guide (default tessitura), Awata, dry vocal, as built in final_v3.
  - The piano-accompaniment variant (`render_guides.py --acc build`) works as well (kappa 0.835).
  - For the main song it also gives a 1-bar intro (first vocal at 3.9 s instead of 7.5 s) and lower ringing
    (10.9 dB).
- **Command:** `run_cover.py --noise-start 2 --strength 1.0 --caption capA_dry --lyric-mode acute`.
  - Acute and plain lyrics make no measurable difference. Acute is kept for continuity with the stress study.
  - K=3 follows the tune even more closely (0.83), but its median ringing is 12.6 dB, over the 12 dB gate, and it is
    closer to the guide.
  - K=1 is too weak (0.59) and skips more lines.
- **Seeds:** 8 per song, ranked with `scripts/picks.py`. The order is:
  1. no line skipped by GigaAM;
  2. validated gates;
  3. kappa;
  4. provisional gates.

  Expect about 7 of 8 usable takes for the main song, and about 1 in 8 with a complete bridge for the alt song.
  For the alt song, also prefer a seed where line-final verbs keep their «т».
- **EN:** not tested in this spike. It should help EN too: on E4 guides EN had the same low kappa (0.31), and the
  G4 guides that fixed EN cost opening lines and ringing. Before EN is switched, run a short EN check: E4 guide,
  K=2, 4-8 seeds on both EN songs.

**How K maps to noise.** The schedule is ComfyUI "simple" with shift 3 and 8 steps. The start sigma at step K is
3t/(1+2t), with t = 1 - K/8:

| K | start sigma |
|---|---|
| 1 | 0.955 |
| **2** | **0.900** |
| 3 | 0.833 |

K=2 matches upstream `cover_noise_strength` of about 0.1; `cover_core.noise_start_step` gives the same mapping.

## Hypotheses and verdicts

| hypothesis | test | verdict |
|---|---|---|
| H0 the RU kappa is a measurement artefact | harness on the guides themselves; f0 plots | rejected: RU guides score kappa 0.735 / 0.762 on their own score (EN 0.83-0.85), recall 0.78 / 0.89 |
| H1a phonetic conflict: Awata's RU phonetics fight the RU text | word-free guides (sine, flute, "la" vocalise) over the same accompaniment | rejected: the words disappear (sine recall 0.00 with 8 of 8 lines skipped; la 0.44; flute 0.37). The melody does not improve, except with sine, which ACE copies as an instrument line |
| H1b the same, tested with the EN guide audio | EN Awata guide audio + RU lyrics | rejected: kappa 0.36, against 0.455 with the RU guide |
| H2 lyric form | plain / acute / lengthen on the RU guide | no effect: 0.42 / 0.455 / 0.46 (seed range 0.28-0.73) |
| H3 timbre reference | separated vocal of `umka_v3_ru_plain` as the timbre input | no effect: 0.47 (E4), 0.37 (G4) |
| H4 natural-RU pitch-corrected guide | not run | not needed after the noised start |
| H5 (new) register floor | per-note hit rate by score pitch | confirmed: see *Register analysis (H5)* |
| caption / language tag (extra) | capA_dry_low; `--ace-lang en` with RU text | no effect on the full songs (main 0.20, 0.21; alt 0.44, 0.40) |
| G4 guides (from final_v3) | t67 guides, excerpt | worse: RU kappa 0.35-0.41, recall 0.56-0.64, opening lines skipped (EN too: recall 0.51) |
| noised-guide start (upstream cover_noise_strength) | `--noise-start K`, K = 1, 2, 3 | **works**: see *Full-song results* |

## H0: measurement validity

Results: `results/h0/` and `results/h0_table.md`. Batch: `results/batch_h0_guides.csv`.

| guide | recall | kappa | pitch acc 50c | voicing recall | onset F1 | skipped | f0 median |
|---|---|---|---|---|---|---|---|
| v3_ru_s1 (main RU, E4) | 0.782 | 0.735 | 0.839 | 0.869 | 0.85 | 0 | 64.0 |
| v3b_ru_c1f (alt RU, E4) | 0.892 | 0.762 | 0.846 | 0.885 | 0.835 | 0 | 63.9 |
| v3_en_c1 (main EN, E4) | 0.785 | 0.828 | 0.892 | 0.921 | 0.917 | 2 | 64.0 |
| v3b_en_r1f (alt EN, E4) | 0.845 | 0.853 | 0.91 | 0.945 | 0.898 | 5 | 64.0 |
| v3_en_c1f_t67 (main EN, G4) | 0.728 | 0.838 | 0.898 | 0.928 | 0.878 | 2 | 67.0 |

- The harness sees our melody in a Russian vocal: kappa 0.74-0.76. This is slightly below EN, probably because
  consonant clusters leave fewer voiced frames.
- GigaAM understands the Awata RU vocal.
- f0 tracking was checked by eye on the plots in `plots/listener/`. In `*_guide_ceiling.png` the f0 sits on the
  score bars.

## Listener check, first listener (liked umka_v3b_ru_cover and umka_v3_ru_plain)

Method: `probes/line_melody.py` on the final_v3 picks (`probes/listener_rows.csv`). The PNGs and per-line numbers
are in `plots/listener/` (`line_melody.json`). Per-line kappa is pitch.melody on each line's window (±1.5 s) with
10 shuffles. It is noisy on lines of 5-10 notes, so read the pattern, not single lines.

| file | whole kappa | pitch acc | onset F1 | per-line kappa median | lines >= 0.5 |
|---|---|---|---|---|---|
| umka_v3b_ru_cover (liked) | 0.47 | 0.588 | 0.774 | 0.50 | 12/24 |
| umka_v3b_ru_runner_up | 0.455 | 0.554 | 0.652 | 0.46 | 8/24 |
| umka_v3b_ru_plain (floor) | 0.07 | 0.039 | 0.231 | -0.05 | 0/24 |
| v3b_ru guide (ceiling) | 0.77 | 0.847 | 0.837 | 0.63 | 19/24 |
| umka_v3b_en_cover (EN reference) | 0.693 | 0.717 | 0.786 | 0.67 | 17/24 |
| umka_v3_ru_cover | 0.266 | 0.427 | 0.515 | 0.34 | 5/24 |
| umka_v3_ru_plain (liked) | 0.014 | 0.007 | 0.179 | 0.01 | 0/24 |
| v3_ru guide (ceiling) | 0.734 | 0.84 | 0.855 | 0.57 | 18/24 |

- **umka_v3b_ru_cover keeps much of our tune.** Plot: `plots/listener/v3b_ru_cover_pick.png`.
  - Verses and choruses follow the score note for note. The exceptions are the lowest notes: G3 is sung as G4, and
    C4 is replaced by F#4.
  - Its onset F1 (0.77) equals the EN reference.
  - The bridge (lines 17-20, per-line kappa -0.13 to 0.13) is not our tune: it is a few held notes at F#4-G4.
- **Its 7 "skipped" lines:**
  - Lines 17-20 (the bridge) are real skips. Neither GigaAM nor Whisper finds any of their words, and the f0 shows
    held notes, not syllables.
  - Lines 5, 13 and 21 («Умка, я здесь») are GigaAM misses. Whisper hears lines 5 and 21 fully and line 13 at 0.67.
  - So there are 4 real skips and 3 ASR misses.
- **umka_v3_ru_plain** is ACE's own tune (kappa 0.01). The listener therefore liked one cover and one plain take.
- **umka_v3_ru_cover** follows the choruses closely. In the verses and the bridge, where the score drops to A3-C4,
  it sings its own line at G4-Ab4 (`plots/listener/v3_ru_cover_pick.png`). This observation led to H5.

## Swallowed word endings (second listener)

The second listener said that in umka_v3b_ru_cover and (probably) umka_v3b_ru_runner_up "the word endings are
swallowed". The probe is `probes/endings.py`. Output: `results/endings_score.txt` and `results/endings_text.txt`.

**Score side.** The v3b_ru_c1f rhythm gives line ends room, so the rhythm is not the cause:

| draft | line-final notes | notes of 1 q or less | rest before the next line |
|---|---|---|---|
| v3b_ru_c1f | 1.5-2 quarters | 0/24 | 0.5 q (an eighth, 0.45 s) after every line |
| v3b_en_r1f | same | same | same |
| v3_ru_s1 | 1.5-2 quarters | 0/24 | 0.25-0.5 q |

In every draft, about 40-45 % of words end on an eighth or shorter. That is normal syllabic setting.

**Text side.** The GigaAM transcript is aligned to the lyric. A word counts as "ending lost" when its start
matches the transcript and its end does not. Results by take group:

| take group | line-final words exact | line-final ending lost | inner words exact | inner ending lost |
|---|---|---|---|---|
| v3b RU guide (Awata) | 0.83 | 0.04 | 0.91 | 0.03 |
| v3b RU cover pick / runner-up (final_v3) | 0.71 / 0.63 | 0.08 / 0.08 | 0.69 / 0.73 | 0.00 |
| v3b RU plain pick | 0.79 | 0.13 | 0.92 | 0.01 |
| v3b RU K=2, steady guide (8 seeds) | 0.71-0.96 | 0-0.17 | 0.71-0.91 | 0-0.05 |
| v3b RU K=2, piano guide (4 seeds) | 0.71-0.79 | 0-0.13 | 0.71-0.86 | 0-0.01 |
| v3 RU cover pick / plain / drums | 0.75 / 0.75 / 0.96 | 0.04 / 0 / 0 | 0.83 / 0.93 / 0.84 | 0.02 / 0 / 0 |
| v3 RU K=2, both guides (8 seeds) | 0.58-1.0 | 0-0.04 | 0.50-0.87 | 0-0.04 |

- **The lost endings in the alt covers are the final «т» of the line-final verse verbs:** «молчит» -> «молчи»,
  «прилетит» -> «прилети», «заговорит» -> «заговори». The heard forms are real words too (imperatives), so the
  final «т» is weak enough for both GigaAM and a listener to lose it.
- These lines end on a held «и» and then a final stop (стучит, молчит, прилетит, заговорит). The main song's lines
  end mostly on open vowels (тишина, темноте, тебе), and its line-final words are almost all exact.
- The plain alt take loses the same words (молчит, прилетит, заговорит). So the cause is ACE's diction of a final
  stop after a held vowel. It is neither the cover method nor our rhythm.
- **K=2 does not remove it:**
  - the steady-guide K=2 takes lose «-т» in seeds 4 and 8; seeds 1, 2, 3 and 7 are clean;
  - the piano-guide takes lose it in seeds 2 and 4; seeds 1 and 3 are clean.
  - The alt pick with all 24 lines (steady guide, seed 2) loses only «звонок» -> «звоно».
- **Fixes:**
  1. Seed selection with this check. This is available now: `probes/endings.py text` on the harness JSONs.
  2. In the lyric (not done here; the brief allows only the two given lyric files): end the alt verse lines on
     open vowels or sonorants instead of «-ит».
  3. In the draft (untested): a quarter rest instead of an eighth before the next line, to give the release time.
     This seems unlikely to be enough, since the plain take with no guide drops the same «т».
  4. Spelling tricks in the ACE text (an untested idea): for example a doubled final consonant.
- Lost endings on inner words in the main song (связь -> свя, каждый -> кажд) are rarer and spread over seeds.

## Register analysis (H5)

Method: `probes/note_register.py`. For each score note it takes the share of the note's frames sung within 50
cents, after the harness's global offset, and pools these by score pitch. Inputs: `probes/register_rows*.csv`.
Results: `results/note_register*.json`.

final_v3 covers at cs 1.0, 4-16 takes per group. Each cell is the hit rate; the median pitch actually sung is in
brackets where it differs:

| group | 55 G3 | 57 A3 | 58 Bb3 / 59 B3 | 60 C4 | 62 D4 | 64 E4 | 65 F4 | 67 G4 | 69 A4 |
|---|---|---|---|---|---|---|---|---|---|
| main EN, E4 guide | - | 0.50 (57.1) | 0.39 (64.0) | 0.51 (60.1) | 0.19 (67.0) | 0.32 | 0.74 | 0.87 | 0.67 |
| main RU, E4 guide | - | 0.10 (69.1) | 0.09 (69.9) | 0.15 (66.0) | 0.12 (67.0) | 0.44 | 0.56 | 0.76 | 0.52 |
| alt EN, E4 guide | 0.41 (55.1) | 0.76 | 0.60 (B3) | 0.12 (64.1) | 0.65 | 0.64 | - | 0.90 | 0.28 |
| alt RU, E4 guide | 0.33 (67.0) | 0.57 | 0.48 (B3) | 0.10 (66.0) | 0.39 | 0.51 | - | 0.82 | 0.71 |

- F#4 (66, alt song only) is not in the table: EN 0.88, RU 0.73.
- On the G4 guides, RU hits the high notes (0.73-0.86) but only 0.24-0.36 of the notes from 60 to 65.
- **On the same guide, EN sings A3 and C4 at pitch.** RU lifts them an octave (A3 -> A4) or replaces them
  (C4 -> F#4).
- On the 8-line excerpt, RU lifts the low notes much less: the sung medians are 57.1, 58.0 and 60.1
  (`results/note_register_excerpt.json`). This is why the excerpt did not reproduce the failure.
- **With the noised start (K=2, main song, `results/note_register_ns.json`), every note is sung at pitch:**

  | note | hit rate, K=2 | hit rate, baseline |
  |---|---|---|
  | A3 | 0.75 | 0.06 |
  | Bb3 | 0.80 | 0.07 |
  | C4 | 0.63 | 0.14 |
  | D4 | 0.86 | 0.11 |
  | E4 | 0.82 | 0.47 |

## Screening on the excerpt (first 8 lines of the main song)

- Guides come from `scripts/make_guides.py`: 69.1 s, with a 2-bar intro, verse 1, chorus 1, one more bar and a fade.
- Every cell has 4 seeds and uses cs 1.0 and capA_dry unless the name says otherwise.
- Full table, with SongEval, PQ, start and gap columns: `results/cells_excerpt.md`.

| cell | recall | kappa (seed range) | pitch acc | skipped per take | f0 med |
|---|---|---|---|---|---|
| RU guide, acute (baseline) | 0.757 | 0.455 (0.28-0.72) | 0.507 | 0,0,0,1 | 65.0 |
| EN guide + EN lyrics (control) | 0.87 | 0.474 (0.34-0.64) | 0.552 | 0,0,1,0 | 64.6 |
| EN guide audio + RU lyrics (H1b) | 0.771 | 0.364 (0.03-0.67) | 0.409 | 0,0,1,0 | 65.5 |
| "la" vocalise lead (H1a) | 0.443 | -0.046 | 0.045 | 4,4,4,4 | 67.0 |
| flute lead (H1a) | 0.371 | 0.168 | 0.242 | 5,4,4,6 | 65.5 |
| sine lead (H1a) | 0.0 | 0.657 | 0.63 | 8,7,8,8 | 63.9 |
| no guide (cs 0, floor) | 0.429 | 0.085 | 0.057 | 2,4,4,3 | 66.9 |
| RU guide, plain lyrics (H2) | 0.757 | 0.42 | 0.494 | 1,0,0,1 | 64.9 |
| RU guide, lengthen (H2) | 0.771 | 0.464 | 0.524 | 1,0,0,0 | 64.5 |
| RU guide + RU timbre ref (H3) | 0.729 | 0.474 | 0.467 | 1,0,0,1 | 65.0 |
| RU guide, low caption | 0.728 | 0.412 | 0.463 | 0,0,0,1 | 65.0 |
| RU guide, ACE language "en", acute | 0.829 | 0.419 | 0.476 | 0,0,0,1 | 65.0 |
| RU guide, ACE language "en", plain | 0.757 | 0.374 | 0.462 | 0,0,0,1 | 65.0 |
| RU G4 guide, acute | 0.572 | 0.354 | 0.473 | 2,0,1,2 | 67.1 |
| RU G4 guide, plain | 0.572 | 0.369 | 0.485 | 3,0,1,4 | 67.1 |
| RU G4 guide + RU timbre ref | 0.557 | 0.37 | 0.461 | 3,2,0,3 | 67.1 |
| RU G4 guide, low caption | 0.642 | 0.41 | 0.488 | 2,0,1,2 | 67.1 |
| EN G4 guide + EN lyrics | 0.51 | 0.465 | 0.568 | 0,3,4,2 | 67.5 |

**What failed and why.**
- The excerpt is too short to show the RU failure: here RU and EN score the same.
- So no excerpt cell could separate the hypotheses, except H1. The word-free guides clearly lose the words: ACE
  takes its syllable plan from the guide codes.
- Screening therefore moved to the full songs.

## Full-song results

Sources: `results/cells_full.md` and `results/cells_piano.md`.

Settings:
- Guides are E4. `guides/*_full*` are copies of the final_v3 guides with the breath-free score MIDI. `*_acc-build`
  guides are re-rendered with the build's piano.
- cs 1.0, capA_dry and acute lyrics, unless the cell name says otherwise.
- "skipped" counts lines that GigaAM (the primary ASR) skipped, per take.

| song | cell | n | recall | kappa (range) | pitch acc | skipped per take | ring dB | SongEval | gap s | first s |
|---|---|---|---|---|---|---|---|---|---|---|
| main | baseline | 4 | 0.759 | 0.221 (0.11-0.27) | 0.414 | 2,1,2,0 | 11.9 | 4.04 | 5.9 | 7.6 |
| main | ACE language "en" | 4 | 0.759 | 0.205 | 0.422 | 2,1,1,0 | 11.8 | 4.05 | 4.3 | 7.7 |
| main | low caption | 4 | 0.75 | 0.197 | 0.413 | 3,1,3,0 | 11.4 | 4.02 | 4.3 | 7.6 |
| main | noised start K=1 | 8 | 0.827 | 0.588 (0.49-0.70) | 0.698 | 0,0,0,0,1,0,3,0 | 11.5 | 4.21 | 1.6 | 7.6 |
| main | **noised start K=2** | 8 | 0.831 | **0.775** (0.74-0.86) | 0.836 | 0,0,0,0,0,0,0,1 | 12.2 | 4.17 | 1.1 | 7.5 |
| main | noised start K=3 | 4 | 0.859 | 0.833 (0.82-0.85) | 0.875 | 0,0,1,0 | 12.6 | 4.19 | 1.0 | 7.5 |
| main | **K=2, piano guide** | 4 | 0.804 | **0.835** (0.82-0.86) | 0.867 | 0,1,0,0 | 10.9 | 4.20 | 0.8 | 3.9 |
| alt | baseline | 4 | 0.72 | 0.418 (0.34-0.51) | 0.511 | 4,4,4,4 | 11.5 | 4.21 | 7.8 | 3.8 |
| alt | ACE language "en" | 4 | 0.716 | 0.404 | 0.51 | 4,4,4,2 | 11.5 | 4.21 | 7.8 | 3.8 |
| alt | low caption | 4 | 0.72 | 0.444 | 0.522 | 4,4,4,3 | 11.6 | 4.21 | 7.0 | 3.8 |
| alt | noised start K=1 | 8 | 0.726 | 0.611 (0.46-0.73) | 0.709 | 5,4,5,4,4,4,4,4 | 11.2 | 4.33 | 3.5 | 4.0 |
| alt | **noised start K=2** | 8 | 0.76 | **0.796** (0.71-0.85) | 0.847 | 4,0,4,2,4,5,4,4 | 11.6 | 4.31 | 1.6 | 4.0 |
| alt | K=2, plain lyrics | 8 | 0.75 | 0.808 (0.67-0.86) | 0.839 | 5,1,6,3,4,5,4,5 | 11.5 | 4.32 | 1.7 | 4.0 |
| alt | K=2, piano guide | 8 | 0.735 | 0.794 (0.74-0.84) | 0.829 | 6,4,4,0,5,5,4,6 | 10.6 | 4.30 | 2.2 | 4.1 |

- Audiobox PQ is flat across all cells (8.08-8.21).
- The main-song baseline matches final_v3 (0.14-0.22), so this driver behaves like the old one.

### Alt song bridge

Method: `probes/line_melody.py` on the K=2 takes (`plots/ns2/`).

- The bridge (lines 17-20) is now sung on our melody: per-line kappa 0.49-0.93, voiced 0.8-1.0, inside the
  detected vocal spans.
- In 9 of 11 acute K=2 takes, GigaAM returns no words for those clips. The plain-lyrics cell does no better.
- So in most seeds ACE sings the bridge tune without recognisable words. In final_v3 the bridge had neither our tune
  nor words.
- The complete takes are: steady guide seed 2, and piano guide seed 4.
- Whisper skips are not used: on RU it flags many lines that GigaAM transcribes fully.

## Copy check (does the noised start copy the guide?)

Method: `probes/guide_leak.py` on the main song, 4 seeds per row (`results/guide_leak_v3.json`); the table shows
medians.
- The similarities are mean frame cosines of log-mel spectra, on the guide's time axis.
- The MFCC distance compares the separated vocal with the Awata guide vocal (timbre, independent of time).

| take | mix sim | accompaniment sim | vocal sim | vocal MFCC distance to Awata |
|---|---|---|---|---|
| guide itself | 0.998 | 0.998 | 1.0 | 0 |
| baseline (pure noise start) | 0.781 | 0.801 | 0.680 | 35.2 |
| K=1 | 0.819 | 0.837 | 0.754 | 37.5 |
| K=2 | 0.845 | 0.860 | 0.795 | 41.9 |
| K=3 | 0.871 | 0.881 | 0.822 | 42.3 |
| plain ACE pick (other tune) | 0.647 | 0.761 | 0.444 | 36.3 |

**Reading:**
- Similarity rises with K. That is expected when a take follows the same notes at the same times.
- It stays far from a copy (1.0).
- The vocal timbre does not move toward Awata.
- The accompaniment similarity rises from 0.80 to 0.86. That could be the synthetic arpeggio leaking into the
  piano. The piano-guide variant avoids the question.
- The alt song was not measured.

**Listen before adopting.**

## Picks to listen to

Source: `results/picks.json`, written by `scripts/picks.py`. The audio is at
`exp_output/ace_ru_cover/audio/cover/<tag>_00001.flac`.

| song | take | why |
|---|---|---|
| main | `v3_ru_s1_full_ru_acute_capA_dry_cs1.00_ns3_s2` | fails no quality gate; kappa 0.841, recall 0.855, nothing skipped |
| main | `v3_ru_s1_full_ru_acute_capA_dry_cs1.00_ns2_s2` | K=2 (recommended); kappa 0.762, recall 0.882, nothing skipped; fails only clicks (provisional) |
| main | `v3_ru_s1_acc-build_ru_acute_capA_dry_cs1.00_ns2_s3` | piano guide; kappa 0.858, recall 0.827, first vocal 3.9 s; fails trailing silence and start level |
| alt | `v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns2_s2` | all 24 lines; kappa 0.786, recall 0.922, line-final verbs keep «т»; fails only buzz (provisional) |
| alt | `v3b_ru_c1f_acc-build_ru_acute_capA_dry_cs1.00_ns2_s4` | piano guide, all 24 lines; kappa 0.844, recall 0.833; but loses «-т» on молчит, прилетит, заговорит; fails trailing silence and clicks |

Compare them with the current finals:
- `exp_output/music_symbolic/finals/umka_v3_ru_cover.flac` (kappa 0.22);
- `exp_output/music_symbolic/finals/umka_v3b_ru_cover.flac` (0.32, or 0.47 breath-free);
- their guides in `exp_output/final_v3/guides/`.

Listen for:
- an Awata-like voice or the synthetic arpeggio in the K=2 and K=3 takes (copying);
- whether the alt bridge words are real Russian;
- the line-final «т» in the alt verses.

## Reproduce

Run everything from the repo root. ComfyUI was started like this:

```
cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=ace-ru-cover-comfy .venv/bin/python main.py --listen 127.0.0.1 --port 8211 --cache-none --output-directory /home/newub/w/vamp-interface/exp_output/ace_ru_cover/audio
```

1. H0:

   ```
   bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch exp_output/ace_ru_cover/results/batch_h0_guides.csv --out-dir exp_output/ace_ru_cover/results/h0
   ```

2. Guides:

   ```
   bash exp_output/music_symbolic/probes/uvrun.sh python exp_output/ace_ru_cover/scripts/make_guides.py exp_output/final_v3/guides/v3_ru_s1.json {orig|la|flute|sine} exp_output/ace_ru_cover/guides --lines 8 --lyrics data/song_spec/lyrics/umka.v3.ru.txt
   ```

   - Run the same for `v3_en_c1`, `v3_ru_s1_t67` and `v3_en_c1f_t67`.
   - Full copies: add `--name v3_ru_s1_full` and leave out `--lines`.
   - Piano guides (and the same for `v3b_ru_c1f`):

     ```
     bash exp_output/music_symbolic/probes/uvrun.sh python exp_output/final_v3/scripts/render_guides.py exp_output/final_v3/builds/v3_ru_s1 v3_ru_s1 exp_output/ace_ru_cover/guides --acc build
     ```

     Then copy `*_acc-build_score.mid` to `*_acc-build_score_sung.mid` for `line_melody.py`.

3. Timbre reference:

   ```
   bash scripts/music_eval/uvrun.sh python exp_output/ace_ru_cover/scripts/vocal_ref.py exp_output/music_symbolic/finals/umka_v3_ru_plain.flac exp_output/ace_ru_cover/audio/ref_v3_ru_plain_vocals.wav
   ```

4. Sweeps:
   - excerpt: `bash exp_output/ace_ru_cover/scripts/sweep_h1.sh`, then `sweep_h2.sh` and `sweep_h3.sh`;
   - full songs: `sweep_full1.sh` to `sweep_full5.sh`.

   One production run:

   ```
   python3 exp_output/ace_ru_cover/scripts/run_cover.py --guide exp_output/ace_ru_cover/guides/v3_ru_s1_full.json --lyrics data/song_spec/lyrics/umka.v3.ru.txt --lang ru --lyric-mode acute --noise-start 2 --seeds 1-8
   ```

5. Scoring:
   - harness: `python3 exp_output/ace_ru_cover/scripts/score.py 'GLOB'`;
   - tables: `python3 exp_output/ace_ru_cover/scripts/cells.py exp_output/ace_ru_cover/results/harness 'GLOB'`;
   - picks: `python3 exp_output/ace_ru_cover/scripts/picks.py`.
6. Probes. Run each in the harness environment: `bash scripts/music_eval/uvrun.sh --with matplotlib python exp_output/ace_ru_cover/<probe> <args>`. The probe and its arguments:

   | probe | arguments |
   |---|---|
   | `probes/line_melody.py` | `probes/listener_rows.csv plots/listener` |
   | `probes/line_melody.py` | `probes/ns2_rows.csv plots/ns2` |
   | `probes/note_register.py` | `probes/register_rows.csv results/note_register.json` (also with `register_rows_excerpt.csv` and `register_rows_ns.csv`) |
   | `probes/guide_leak.py` | `probes/leak_rows.csv results/guide_leak_v3.json` |

   `probes/endings.py` needs plain python3 only:
   - `python3 exp_output/ace_ru_cover/probes/endings.py score exp_output/final_v3/builds/{v3b_ru_c1f,v3_ru_s1,v3b_en_r1f}`;
   - `python3 exp_output/ace_ru_cover/probes/endings.py text <harness JSONs>`.

Running more than two harness processes at once can make faster-whisper run out of GPU memory. That happened once
(`probes/oom_error_v3b_low_s4.txt`); the take was then re-scored on its own.

## Files

Scripts (`scripts/`):
- `make_guides.py`: guide variants on a final_v3 guide's time origin: the original crop, or a "la" vocalise, flute or
  sine lead over the same steady accompaniment. Also cuts a first-N-lines excerpt and its lyric excerpt.
- `run_cover.py`: the ACE cover driver (the final_v3 run_ace cover workflow) on port 8211. It takes the lyric file
  explicitly and adds `--ace-lang`, `--noise-start K` (KSamplerAdvanced on the guide latent) and `--timbre-ref`.
- `score.py`: runs the harness batch over takes matching a glob; scored takes are skipped.
- `cells.py`: table of cell medians: recall, kappa, pitch acc, onset F1, skipped lines, f0, ringing, SongEval, PQ,
  first vocal, gap and failed gates.
- `summ.py`: a one-row-per-JSON summary (used for H0).
- `picks.py`: ranks the full-song takes per song and writes `results/picks.json`.
- `vocal_ref.py`: writes the harness's cached separated vocal of a file as a WAV (the timbre reference).
- `sweep_h1.sh`, `sweep_h2.sh`, `sweep_h3.sh`: the excerpt screens:
  - h1: H1;
  - h2: H2, H3 and the G4 guides;
  - h3: the caption and the language tag.
- `sweep_full1.sh` to `sweep_full5.sh`: the full-song rounds:
  1. baseline, language tag and caption;
  2. K=1-3;
  3. K=1-2 on 8 seeds;
  4. the piano guide;
  5. the alt-bridge follow-up.

Probes (`probes/`):
- `line_melody.py`: whole-song and per-line melody numbers, plus f0-vs-score PNGs.
- `note_register.py`: per-note hit rate by score pitch (the register floor).
- `guide_leak.py`: take-vs-guide similarity and vocal timbre distance (the copy check).
- `endings.py`: line-final and word-final losses in the GigaAM transcript, and line-end note and rest lengths in the
  score.
- `*_rows.csv`: the inputs of the probes.
- `oom_error_v3b_low_s4.txt`: the one harness OOM.

Results:
- `results/h0/`;
- `results/harness/`: 152 takes. `results.csv` there holds only the last batch, so read the JSONs;
- `results/cells_*.md`, `results/h0_table.md`;
- `results/note_register*.json`, `results/guide_leak_v3.json`, `results/endings_*.txt`;
- `results/picks.json`, `results/batch_*.csv`.

Plots are in `plots/listener/` and `plots/ns2/`; logs are in `logs/`.

## Open points

- **Listen** to the picks above for guide leakage (voice, synthetic arpeggio), for the alt bridge words and for the
  final «т». The copy check is only a proxy.
- **EN with the noised start** is untested. Before EN is changed, run an E4 guide with K=2 and 4-8 seeds on both EN
  songs.
- **Alt bridge words:** about 1 seed in 8 sings them. Untested ideas:
  - the 2-bar hook draft `v3b_en_c3`;
  - "lengthen" on the bridge words only;
  - K=2 with a cover strength below 1.0.
- **Alt line-final «-ит» verbs:** the «т» is lost in about half the seeds, in plain takes too. Options: pick seeds
  with the endings check, or rewrite those line ends (a lyric change, outside this spike).
- **Node:** the noised start needs no node change (it uses KSamplerAdvanced). Upstream's `cover-nofsq` (the raw VAE
  latent as the cover source instead of FSQ codes) is in the upstream code but was neither implemented nor tested
  here; melody no longer needs it.
- **The excerpt is not a valid screen** for RU covers; use full songs.
- **Whisper** is unreliable as a second RU skip detector on these takes: it flags lines that GigaAM transcribes fully.
