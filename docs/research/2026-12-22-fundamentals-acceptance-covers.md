---
status: live
topic: music-generation
---

# Fundamentals acceptance: sung covers of the blues, jazz and modal drafts (2026-12-22)

Tasks 45 (blues), 48 (jazz), 51 (modal) of the composer-fundamentals plan. Archive, scripts and every number:
`exp_output/fundamentals_acceptance/` (`{blues,jazz,modal}/cover/` hold takes, logs, results, guide JSON and MIDI;
`scripts/`, `lyrics/`, `transpose_choice.md`, `cell_table.md`, `per_line_misses.md`). Audio (guides, takes) is on disk and
git-ignored; nothing was deleted. **Status: stopped early at Kirill's request.** The blind listening pack, the MP3 set and the
README were not built (`scripts/make_pairs.py` is written, not run). A root-cause investigation of the low blues and jazz
word recall runs separately; this document records only what was measured.

## Result in one table

Per-cell medians over seeds 1 to 8 (harness v1.4, GigaAM primary). Pass-all = no skipped line, no failed validated gate,
kappa at least 0.5. Swing is the ratio of the mix (`scripts/swing_probe.py`, the electro run's peak rule); the guides measure
blues 2.00, jazz 1.39, modal 1.00.

| song | cell | n | pass-all (no skipped, no failed gate, kappa>=0.5) | skipped lines med | kappa med | note hits med | recall med | ring dB med | swing med | MFCC to guide med | acc sim med |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blues | cov_blues_k2 | 8 | 0/8 | 5.5 | 0.501 | 0.934 | 0.259 | 10.1 | 2.071 | 49.75 | 0.739 |
| blues | cov_blues_k3 | 8 | 0/8 | 4.5 | 0.674 | 0.966 | 0.304 | 11.1 | 2.071 | 53.6 | 0.759 |
| blues | cov_bluesplain_k3 | 8 | 0/8 | 5.5 | 0.681 | 0.956 | 0.232 | 10.75 | 2.071 | 52.2 | 0.748 |
| jazz | cov_jazz_k2 | 8 | 0/8 | 6.0 | 0.34 | 0.72 | 0.069 | 7.65 | 1.389 | 56.25 | 0.441 |
| jazz | cov_jazz_k3 | 8 | 0/8 | 6.0 | 0.75 | 0.882 | 0.091 | 9.15 | 1.45 | 60.85 | 0.447 |
| jazz | cov_jazzvt_k2 | 8 | 0/8 | 6.0 | 0.269 | 0.698 | 0.136 | 7.1 | 1.37 | 55.8 | 0.448 |
| jazz | cov_jazzvt_k3 | 8 | 0/8 | 5.5 | 0.776 | 0.882 | 0.125 | 9.1 | 1.389 | 60.2 | 0.446 |
| modal | cov_modal_k2 | 8 | 0/8 | 0.0 | 0.307 | 0.833 | 0.921 | 7.7 | 1.126 | 38.35 | 0.714 |
| modal | cov_modal_k3 | 8 | 4/8 | 0.0 | 0.515 | 0.908 | 0.947 | 8.7 | 1.038 | 34.45 | 0.778 |

- **Modal works.** K=3: 0 skipped lines in all 8 seeds, recall 0.95, note hits 0.91, 4 of 8 takes pass everything. K=2 has
  recall 0.92 but kappa 0.31 (melody_shape fails on 8 of 8).
- **Blues and jazz do not.** Melody and groove are held (blues note hits 0.93 to 0.97, swing 2.07 against a guide at 2.00;
  jazz K=3 kappa 0.75, note hits 0.88, swing 1.45 against 1.39) but word recall is 0.07 to 0.30 and 4 to 6 of the 8-9 lines are
  skipped in every take. No blues or jazz take passes.
- **K=3 beats K=2 on melody in all three songs** (kappa 0.67 vs 0.50 blues, 0.75 vs 0.34 jazz, 0.52 vs 0.31 modal; note hits
  higher), as in the earlier runs. K=2 jazz takes fail melody_shape.

## Settings

- **Transpose** (coordinator ruling: build `--tessitura 67`, median G4, with the vocal floor at or above E4; the reasoning is in
  `transpose_choice.md`): blues +1 (vocal E4 to E5, key E), jazz +5 (Eb4 to F5, key Eb, 3 notes under E4), modal -4 (E4 to B4,
  key C# dorian, `keyscale` "C# minor"). The first blues build at -1 (floor D4) was made before the ruling and is superseded; kept in
  `blues/cover/builds/blues_ru_a1_tr-1_*` and `guides/`, no cover was made from it.
- **Guide:** `scripts/build_guide.sh SONG TRANSPOSE`: build from `score` to `mix` with `--tempo flat`, voice config Awata Weak v3,
  pexp 60, `pitch_vowels ru/x ru/y`, vibrato added after the pitch load, then `guide.py --acc texture` (the style's pattern-engine
  stem plus kit; the feel is in the score: shuffle for blues, swing for jazz, straight for modal) and the full-length copy.
  Guide length: blues 158 s at 60 bpm, jazz 74 s at 120, modal 49.5 s at 96. The guides carry no `meter` key, so the cover driver
  sends time signature 4.
- **Cover:** ACE-Step 1.5 turbo cover, cover strength 1.0, `--lyric-mode acute`, noised-guide start K=2 and K=3, seeds 1 to 8,
  ComfyUI on port 8244 (`systemd-run --user --scope -p MemoryMax=32G`, `--cache-none`). Captions (added to
  `exp_output/final_v3/scripts/ace_common.py`, the capA_dry vocal wording, no artist names): `blues_shuffle` "slow blues shuffle in
  4/4, piano, walking bass, brushed drums, dry close-mic female vocal, minimal reverb, intimate, 60 bpm"; `jazz_swing` "medium swing
  jazz standard, walking bass, brushes, jazz piano, ..., 120 bpm"; `modal_soul_jazz` "1960s modal soul-jazz, Dorian piano riff,
  straight-eighth groove, ..., 96 bpm".
- **Lyrics:** the lyric files' own section tags (`[verse1..3]`, `[a][a][b][a]`, `[chorus1][chorus2]`). The blues file has `ф+леш-кой`
  (the `+` before a consonant), which the acute converter rejects; the ACE cover used a scratch copy with `фл+еш-кой`
  (`lyrics/umka_blues.ru.txt`); the data file is unchanged. The score builder tolerated the original, so the guide was sung from it.
- **Harness:** `scripts/score.py` (harness v1.4 through the pinned `scripts/music_eval/uvrun.sh` environment, which `.venv-music`
  cannot replace: it lacks faster-whisper, gigaam, audio-separator), note hits, guide-copy probe, swing probe, ranking `scripts/picks.py`
  (no skipped line, validated gates, kappa floor, provisional gates, note hits, recall).

## Variant arms (what changed, what came of it)

Both were tried because the main cells' word recall was far below the modal song's. They were set up as settings retries, not as
a diagnosis, and no cause is claimed.

- **Blues, plain lyrics** (`cov_bluesplain_k3_*`, K=3, seeds 1 to 8): the acute stress marks removed (`--lyric-mode plain`), everything
  else as the main K=3 cell. Result: skipped lines median 5.5 (main K=3: 4.5), recall 0.23 (0.30), kappa 0.68 (0.67), 0 of 8 pass.
  Not better. Its best take ranks first only because of fewer failed provisional checks, with 6 skipped lines.
- **Jazz, ACE-style tags** (`cov_jazzvt_k2_*`, `cov_jazzvt_k3_*`, seeds 1 to 8): the lyric tags `[a]`/`[b]` replaced by `[verse]`/`[bridge]`
  (`lyrics/umka_jazz_verse_tags.ru.txt`), everything else as the main cells. Result: K=3 skipped 5.5 (6.0), recall 0.125 (0.091),
  kappa 0.78 (0.75); K=2 recall 0.136 (0.069). Slightly higher recall, still 0 of 8 pass; the difference is within seed spread.
- No other arm was started. The listening pack and further variants were stopped by the coordinator.

## Per-line misses, best blues and jazz takes

Full tables with both ASRs in `per_line_misses.md` (blues: `cov_blues_k3_s8`, `cov_bluesplain_k3_s8`, `cov_blues_k3_s7`; jazz:
`cov_jazz_k3_s4`, `cov_jazz_k3_s3`, `cov_jazzvt_k3_s3`, `cov_jazzvt_k3_s4`; modal `cov_modal_k3_s2` for contrast). GigaAM coverage:

- **cov_blues_k3_s8** (best main-cell blues, rank 2 overall): lines 1 and 2 (the doubled "пять пультов на столе, а толку нет") 0.14 and
  0.00; line 3 0.83 ok; line 4 0.71 ok; line 5 (the repeat of line 4) 0.14 skipped; line 6 0.17 skipped; lines 7, 8, 9 (verse 3: "киоск
  зависает...", twice, and "а Умка знает...") 1.0 each. Whisper agrees on 1, 2, 6; it also skips 3 and 4.
- **cov_blues_k3_s7**: lines 1, 2, 3, 6 skipped (0.14, 0.14, 0.0, 0.17), line 5 garbled 0.57, lines 4, 7, 8, 9 ok (0.71, 1.0, 1.0, 1.0).
- **cov_jazz_k3_s4** (fewest skipped, 1): line 1 0.38 garbled, lines 2, 3 1.0, line 4 0.4 garbled, line 5 0.8, line 6 0.75, line 7 0.29
  skipped, line 8 0.6 garbled. Whisper skips lines 1 to 5.
- **cov_jazz_k3_s3 / cov_jazzvt_k3_s3**: line 1 skipped in both (0.0); line 8 ("а Умка весь музей включает") garbled in all four
  jazz takes shown (0.4 to 0.6); lines 6 and 7 skipped or garbled in most.
- **cov_modal_k3_s2**: 7 of 8 lines at 0.8 to 1.0 in both ASRs; the last line (the refrain) 0.6 garbled.
- In both blues and jazz the verse's first lines are the ones lost; modal's two refrains read well. The first blues verse is the
  doubled line; the first jazz line is the first of the 16-bar A.

Facts about the three texts, listed without a conclusion drawn: blues lines 7 to 12 syllables per 4 bars at 60 bpm (about 16 s per line); jazz
9 syllables per 4 bars at 120 bpm (8 s); modal 5 to 7 syllables per 2 bars at 96 bpm (5 s). The guides themselves were not run through the ASR
(not measured).

## Other things seen

- **Clicks:** the blues takes' click positions sit on whole seconds (2.00, 8.00, 15.00, 16.00, ...), which at 60 bpm are the beats, and
  the clicks check fails on 5 or more of 8 takes (provisional). Whether they are real artifacts or the kit's hits read as clicks is not checked.
- **trailing_silence** fails in some jazz and blues takes (the guides' outro is 11 s in the blues build).
- **Swing:** takes keep the guide's feel (blues 2.0 to 2.07 vs 2.00; jazz 1.05 to 1.56 vs 1.39, seed-dependent: seeds 1, 2, 6 at K=3 read
  1.05 to 1.15; modal 1.04 to 1.2 vs 1.0).
- **Guide copying:** vocal MFCC distance to the guide: blues 41 to 58, jazz 55 to 72, modal 33 to 43 (the electro covers sat at 37 to 40;
  P1's guided vocals 30); accompaniment similarity blues 0.74 to 0.79, jazz 0.44, modal 0.71 to 0.78.

## For Kirill's ear (not fixes)

- Jazz: the bridge returns home plagally, with no turnaround.
- Modal: a near-static Fm7/Bb7 chant (here transposed to C#m7/F#7) ending on the fifth.
- Blues: the shuffle is 2.0 in the guide and in the takes.
- Not yet listened to by anyone: the blind K=2/K=3 pairs and best takes were not built; take the audio straight from
  `exp_output/fundamentals_acceptance/audio/cover/cov_<song>_k{2,3}_s<seed>_00001.flac` (best picks in each `results/picks.md`).

## Open

- Why blues and jazz lose words while modal does not (investigation running separately).
- The blind K=2 vs K=3 pairs and best takes per song (`scripts/make_pairs.py`, ready), the MP3 folder and README.
- `listening_pack.py build` was run once on the three drafts (previews, pack `exp_output/song_spec/listening/fundamentals_acceptance`,
  key in `_keys/`); no ratings.
