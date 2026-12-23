# English twin of jazz_ru_v6: build report (words v2)

Status: v2 is built to the guides, normal and square. No ACE covers were run. v1 was composed and checked only.
Archive: `exp_output/pipeline_runs/2026-12-23-jazz-en/` (README there).

## Commands

New words (same syllables and stresses), saved as `umka_jazz_en_v3.en.txt` in this folder:

    bash exp_output/pipeline_runs/2026-12-23-jazz-en/scripts/version.sh v3

It exits 0 when all is clean, 3 when the guides exist but something needs a look, 1 when nothing was built. A word CMUdict
lacks goes into `HAND` in `english.py`; a word with two pronunciations goes into `INTENDED`.

Covers (not run), normal and square, K=3, then the same with the name respelled for ACE:

    R=exp_output/pipeline_runs/2026-12-23-jazz-en; L=$R/lyrics/umka_jazz_en_v2.en.txt
    bash $R/scripts/covers.sh $L en2d:jazz_en_v2_d_acc-texture en2sq:jazz_en_v2_square_d_acc-texture
    ACE_RESPELL="Umka=Oomka" bash $R/scripts/covers.sh $L en2oo:jazz_en_v2_d_acc-texture
    .venv-music/bin/python $R/scripts/key_words.py $R/results en2d umka,museum

## Settings, and where they were found

- Voice: `exp_output/guide_pitch_p1/scripts/cfg_pexp100.json` (Awata Weak v3, colour 4, pexp 100, pitch model on), then
  `add_vibrato.py`, rendered with `DiffSingerEnglishPhonemizer`, as `guide_pitch_p1/scripts/build_vib_arm.sh` did. The
  Russian `pitch_vowels` fix is not needed: the pitch dictionary types every en/ vowel as a vowel (`logs/en_vowel_types.txt` in the archive).
- Guide: carved band without bass. Transposition -3, as the Russian song (E minor, median G4, lowest note E4).
- Covers: `--lang en --lyric-mode plain` (`exp_output/ace_k3_production/scripts/sweep.sh`, `guide_pitch_p1/scripts/sweep_en.sh`;
  acute is unmeasured for English), K=3, cs 1.0, caption jazz_swing, seeds 1-8, as the Russian jazz.

## Checks

| Check | Normal | Square |
|---|---|---|
| Draft equals the Russian one (notes, onsets, durations, chords, bars, key, tempo; `.abc` byte for byte) | same | same |
| Built score equals the Russian build (132 vocal notes with breaths, 436 band notes, 282 drum hits, after swing) | same | same |
| Syllables and stresses per line | same | same |
| Longest syllable | 0.72 s | 0.72 s |
| Lone short syllables | none | none |
| Dropouts in the guide | none | none |
| Clearance gate | pass | pass |
| Phonemes, 92 words | 0 wrong, 7 on our own reading | same |
| Composer's validators | 2 findings, one cause | same |
| Consonant clusters on off-beat eighths | 7 | 5 |

`test_same_music.py` first proves it can fail: a changed pitch, onset, duration or chord is caught.
The built score is compared with `jazz_ru_v6_hard`, the newest Russian build. The first build, `jazz_ru_v6`, has 438 band notes:
it was made before the band fixes 8bc54c24 and 980c4b8b. Its sung notes and drums are the same.

## "museum" (sung key, seconds after swing)

| Place (lines 1 and 7) | mu | se | um |
|---|---|---|---|
| Normal, first | E4 0.19 | B4 0.45 | G4 0.27 |
| Normal, second | F#4 0.19 | G4 0.72 | F#4 0.45 |
| Square, first | E4 0.45 | B4 0.45 | G4 0.45 |
| Square, second | F#4 0.19 | G4 0.72 | F#4 0.45 |

"-se-" is the highest every time and the longest in three of the four. In the square version's first "museum" the three syllables are
equally long and "mu-" is on beat 2, so only the pitch (a fifth up) and beat 3 carry the stress. That is the one to listen to.
In the normal version "mu-" falls off the beat both times.

## Words

Full table: `results/words_jazz_en_v2.md` in the archive (the square one is identical). None is wrong. Read from our own entries, not CMUdict:
Umka's UW M K AH Z, Umka UW M K AH, 'em AH M (twice, no TH), remotes R IH M OW T S, close K L OW S (not Z), a AH.
"every" is EH V R IY (two syllables), "videos" V IH D IY OW Z (three).

The first v2 build sang the article "a" wrongly: the engine takes the lyric "a" for its own phoneme en/a. The archive's
`build_en.py` now sends AH, and both guides were rebuilt.

## How ACE sang "Umka" before

- Spelling sent: plain "Umka" (`data/song_spec/lyrics/umka.v3b.en.txt`, `umka.v3.en.txt`).
- Whisper heard a word starting "umka" 32 times in the 48 of the 8 K=3 takes (`exp_output/ace_k3_production/results/harness/EN_K3_s*.json`);
  the rest came out as "once", "um come", "omka", "uncle". That spelling does not say OOM or UM.
- So the vowel was measured (`probes/umka_vowel.py`), by comparing it with the same take's own "oo" and "uh" words:

| Song, cell | Guide's own voice as OOM | Takes as OOM | Method check: oo / uh words right |
|---|---|---|---|
| v3b, K=3 | 6 of 6 | 9 of 48 | 0.79 / 0.93 |
| v3b, K=2 (4 seeds) | same guide | 8 of 24 | 0.75 / 0.92 |
| Electro-swing, K=3 | 1 of 6 | not usable | 0.42 / 0.75 |

On v3b ACE mostly sang UM-ka although the guide sings OOM-ka. The electro-swing result is void: the method fails on that guide's own voice.
So this is one song, with only 6 "oo" reference notes per take, and nobody has confirmed it by ear.

**Proposal:** send "Oomka" to ACE only (`ACE_RESPELL="Umka=Oomka"`, `scripts/run_cover_en.py`). The lyric file, the guide and the
scorer keep "Umka". Checked offline (`run_cover_en.py --show`); its effect on ACE is unmeasured, so it is off by default. Run it
beside the plain spelling on the same seeds.

## Shared scripts: what English would need

Nothing shared was changed.
- `scripts/music_symbolic/stress.py`, `EN_LEXICON`: add `"a": "AH0"` (every English song with the article is affected) and `"'em": "AH0 M"`.
- `scripts/music_spec/ace_lyrics.py`: `respell` knows Russian only; an English table would replace `run_cover_en.py`.
- `jazz_rewrite/check_rules.py`: its cluster rule reads Cyrillic letters only, so it never fires on English; `check_words_en.py` does it here.
- `check_steps.py` was not run: it reads the playground's step files, and the English song has none.

## Concerns

- **Punctuation, line 3:** it ends with ";" while lines 1 and 7, on the same melody, end with ":". The validators want the
  same kind of ending; a comma or colon after "sound" clears both findings.
- **Clusters on short off-beat notes:** walks, (por)traits, (inter)nets, its, still, and (twice). The Russian song has none. Listen for swallowed consonants.
- **Pitch:** more notes sit over 50 cents off than in the Russian guides: 10 and 8 of 122 against 3 and 2 (`results/note_pitch_*.txt`). Most are
  unstressed words such as "the", "to", "and"; the worst is "to" in line 2, two semitones low (normal). The pitch model is random per render.
- **K=2 or K=3:** the recipe asks new songs for both. `covers.sh` runs K=3, as the Russian jazz did; `NOISE_START=2` with another cell name gives K=2.
