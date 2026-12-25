# ACE cover production recipe (current settings)

This is the one place that says which settings a new ACE cover run uses today. It is mutable: when an experiment
or a listening verdict changes a setting, update the row here in the same commit as the dated research doc. Every
brief for a GPU cover run copies its settings from this table and names this file; a brief written from memory is
how the mistake below happened.

## Settings

| Setting | Current value | Why (evidence) | Open question |
|---|---|---|---|
| Register | Build with `--tessitura 67` (melody median G4); no sung note below E4 | ACE's Russian voice lifts every note below about E4 (A3 sung as A4); G4-centred guides hold, higher guides lose lines (`docs/research/2026-12-21-ace-ru-cover-noised-start.md`, *Cause: register, not language*; electro-swing *Tessitura*) | — |
| Swing / shuffle | Must be in the guide (but see *Guide accompaniment*: a full band costs the words): render the guide from the score with the feel applied (`--acc texture`); measure the swing ratio of guide and covers | ACE does not swing from the caption (plain ACE 0.98–1.07); in cover mode it copies the guide's timing (`2026-12-21-electro-swing-acceptance.md`, *Answer*) | — |
| Noised start K | Production default K=2 (`--noise-start 2`); for new songs run K=2 **and** K=3 seed-matched and let the ear choose | K=2 kept only by a narrow pre-registered rule (`2026-12-21-ace-k3-production.md`); K=3 wins melody and words for every RU guide singer and at 122 bpm, where K=2 loses notes (electro-swing) | Kirill's blind A/B in `finals/mp3_k3_ab/`; if it favours K=3, set K=3 here |
| Encoder jitter | off (`--jitter off`, the driver's default since 2026-12-24) | ComfyUI's encoder adds noise that depends on the server's previous job; off makes a take exactly repeatable (`docs/number-guide/findings.md`). `--jitter <number>` = repeatable noise, `stock` = old behaviour |
| Rounding of the guide's codes | `comfyui` (`--rounding comfyui`, the default) | `authors` keeps about 7 points more right notes in six songs, a little fewer in the blues, and raises the buzz number by about 3 dB (`exp_output/pipeline_runs/2026-12-25-rounding-listening/README.md`) | Waits for Kirill's blind listen |
| ComfyUI start | without `--cache-none`, still under `MemoryMax=32G`; `--no-aas` when nobody reads the lyric measurement | keeps the model loaded: 0.9 s instead of 3.6 s a take, same samples (`exp_output/pipeline_runs/2026-12-25-resident-model/`). Keep `--cache-none` for big image and video models |
| Guide accompaniment, 2026-12-23 | **Carved band guide** for songs with rests. Before any cover, run `diagnosis_recall/dropouts.py` on the guide: it must report none after the first sung note. Jazz: band without bass (`nobass_guide.py`). Blues: keep the bass (`fullband_guide.py`), or the pauses are digital silence. Rank takes on the product name (`key_words.py`) and dropouts before recall | Voice-only guides give a dropout in 8 of 8 takes on both songs tested; carved band: recall 0.89-0.91 on the new jazz and 0.90 on the new blues, 0-2 dropouts (`docs/research/2026-12-23-long-vowels-and-barks.md`) | The row below is for the old songs with long vowels |
| Guide accompaniment | Band textures: **vocal-only guide** (`--acc none`) until the carved band guide (default in `guide.py` since 55f26a40; gate in the guide JSON `clearance`) passes its jazz GPU check; nocturne/electro/riff guides unchanged. Check every band guide with `exp_output/fundamentals_acceptance/diagnosis_recall/band_vs_voice.py`: the voice must lead the band in 3–8 kHz on sung windows | Jazz spikes 2026-12-22 (`spike_jazz_words`, `spike_thin_band`): with the band K=3 recall is 0.09, vocal-only 0.82, kit only 0.31, band at −12 dB 0.64. The jazz kit (brushes, ride) is 16 dB over the voice in 3–8 kHz; the guides that keep their words have the voice 13–21 dB over there (`docs/research/2026-12-22-ace-cover-input-math.md`). The vocal-only covers keep the vocal's swing (separated vocal 1.17 vs 1.16 with the band) | **Under review (2026-12-23):** voice-only guides cause audible dropouts in songs with rests (8 of 8 jazz takes; carved band 3 of 8, `spike_gap_band`). Until settled, run both the voice-only and the carved band guide (no bass) and count dropouts with `diagnosis_recall/dropouts.py`. A high-shelf or quieter kit that keeps the words; whether ACE's own band can be made to swing |
| Seeds | The 8 production seeds per cell, ranked by `scripts/music_eval/rank.py` since 2026-12-24 | Single-seed losses (hook lines, clicks) are common; ranking handles them | Test bench 1.5 (2026-12-24): the tune gate is `notes_right` of at least 0.75, no longer kappa; score older takes again before comparing. The old `picks.py` ranks by kappa and does not see dropouts: do not use it for new songs |
| Cover strength | cs 1.0 | All production runs | — |
| Lyric form | `--lyric-mode acute` (RU stress marks) | `2026-12-21-ace-ru-cover-noised-start.md` | — |
| Borrowed words with a hard «е» (RU) | Add the stem to `scripts/music_spec/pronounce_ru.py` before building the guide; guide singer and ACE both follow it | Kirill heard «флешки» sung with a soft «л» (`docs/research/2026-12-23-long-vowels-and-barks.md`, *Kirill's verdict*). Word scoring cannot hear it | The list holds only words someone has checked |
| Words that covers lose | Before building, read the lines aloud across word borders: no small vowel word between consonants where the joined sound is another word, no two vowels meeting at a word border, no clipped words on held notes, the product name on a long note | New words by these rules raised the blues from 0.906 to 0.975 (`docs/research/2026-12-24-rewrite-lost-words.md`) | "Umka" in English is clear to Kirill, but the recogniser cannot write it: do not reject English takes for the name |
| Caption | Descriptive genre words in the dry style of `capA_dry` (no reverb or ambience words); no artist names | Dry caption reduces ringing; a drier caption does not recover notes, so keep the genre words (electro-swing) | — |
| ACE time signature | "4" for 4/4 songs | Production covers | — |
| RU guide voice | **CHiAKi v1.8.1**, pitch-model expression 60 + vibrato (`cfg_chi_pexp60.json`, `scripts/build_voice.sh` of the 2026-12-23 runs) | Kirill, 2026-12-24: "I like CHiAKi". Covers keep the words as well as Awata's, and the terms allow paid work with the credit "Guide Vocal: CHiAKi (DiffSinger)" (`2026-12-23-chiaki-guide-retest.md`) | Plain or softer (tension -20, breathiness +25): plain: in English softer sounded worse and trembled (2026-12-24); not compared in Russian. Note starts are looser than Awata's. Awata (pexp60fixvib) stays only as the comparison voice: nothing made with it may be sold |
| EN guide voice | **CHiAKi v1.8.1 plain**, `cfg_chi_pexp60.json` + vibrato, the same as RU | Kirill, blind, 2026-12-24: CHiAKi plain and Awata good, CHiAKi softer only decent; slight tremble in the last two (`2026-12-24-rewrite-lost-words.md`). Awata may not be sold | Is the added vibrato on short notes the cause of the tremble? |
| Scoring | Harness `scripts/music_eval/` v1.5; rank takes with `python -m scripts.music_eval.rank` (skipped lines, product name, holes, gates, lost words, notes right) | Validated harness | — |
| Listening tests | Blind, same seed and loudness, one version hidden in the set twice; a setting changes only after a second set with another seed agrees | The same take got two different verdicts on one day (`docs/research/2026-12-24-rewrite-lost-words.md`, *One listen is not enough*) | Voice choices made before this rule are provisional |
| Screening | Full songs only, never 8-line excerpts | Excerpts do not reproduce the RU register failure | — |

## The mistake this file prevents (2026-12-22)

The first brief for the composer-fundamentals acceptance covers was written from memory. It got four settings wrong:
- it let the worker pick the key by ear, and the jazz draft went down to Bb3, below the E4 floor;
- it said nothing about putting the swing in the guide;
- it ran K=2 only, although every experiment since the K=2 rule favours K=3 and the jazz is 120 bpm;
- it allowed 3 seeds instead of the 8 ranked production seeds.

Kirill asked for a recheck. The settings were scattered across five dated research docs, and the "current" value of
each was only clear after reading all of them. The fix was sent to the running worker before its takes were final.

Rule: before briefing any cover run, open this file, copy the table's values into the brief, and check the dated docs
newer than this file's last change for anything that moved.
