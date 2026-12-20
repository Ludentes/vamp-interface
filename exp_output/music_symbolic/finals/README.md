# Umka songs, symbolic route: the rendered files

Mastered at -14 LUFS / -1 dBTP. Audio is git-ignored; rebuild with `../reproduce.sh`.

| File | Role | Draft | Rating | QC |
|---|---|---|---|---|
| `umka_ru_final_ru_s5.flac` / `.mp3` | final | `data/song_spec/drafts/umka_v2/ru_s5.abc` | melody approved, 4.9 | pass |
| `umka_en_final_en_s5.flac` / `.mp3` | final | `data/song_spec/drafts/umka_v2/en_s5.abc` | melody approved, 4.6 | FAIL: master_clicks |
| `umka_ru_alt_candidate_ru_S3.flac` / `.mp3` | candidate | `data/song_spec/drafts/umka_v2/ru_S3.abc` | unrated | FAIL: master_clicks |
| `umka_en_alt_candidate_en_S2.flac` / `.mp3` | candidate | `data/song_spec/drafts/umka_v2/en_S2.abc` | unrated | pass |
| `umka_ru_awata_voice_candidate_ru_s5_awata.flac` / `.mp3` | voice_candidate | `data/song_spec/drafts/umka_v2/ru_s5.abc` | A/B: other voice | FAIL: master_clicks |
| `umka_en_awata_voice_candidate_en_s5_awata.flac` / `.mp3` | voice_candidate | `data/song_spec/drafts/umka_v2/en_s5.abc` | A/B: other voice | pass |
| `umka_ru_v1_ru_s5_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/yue2/ru_s5.abc` | A/B: previous final | pass |
| `umka_en_v1_en_s5_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/yue2/en_s5.abc` | A/B: previous final | pass |
| `umka_ru_alt_v1_ru_S3_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/staged/ru_S3.abc` | A/B: previous candidate | pass |
| `umka_en_alt_v1_en_S2_v1.flac` / `.mp3` | v1 | `data/song_spec/drafts/staged/en_S2.abc` | A/B: previous candidate | pass |
| `umka_ru_ace_reference_best_of_16.flac` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |
| `umka_en_ace_reference_best_of_16.flac` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |

v2 vs v1 (what changed and why): `ru_diction/report.md`.

Stems (vocal with reverb, piano with reverb, dry vocal) are in `../<song>/final/stems/`.
Credits and licences: `CREDITS.md`.

## New lyrics (v3 / v3b), ACE-Step 1.5 steered by our score (2026-12-21)

Lyrics: main «Умка светит для тебя» / "Umka keeps the light for you" (`data/song_spec/lyrics/umka.v3.{en,ru}.txt`)
and alternative «Умка, я здесь» / "Umka, I'm here" (`umka.v3b.{en,ru}.txt`). ACE-Step 1.5 turbo at 66 bpm. A
`cover` take is ACE's cover mode over our sung guide (Awata voice with our melody, `exp_output/final_v3/guides/`).
A `plain` take is ACE alone, with no guide. Every file was picked by the measurement harness; decisions and all
numbers are in `exp_output/final_v3/report.md`. Audio is git-ignored. Each take's settings are in
`exp_output/final_v3/takes/<take>.json`.

| File | Song | How it was made | Harness notes |
|---|---|---|---|
| `umka_v3_en_cover.flac` | main EN | cover, G4 guide, strength 0.85 | sings our tune (kappa 0.68); start a bit quiet |
| `umka_v3_en_plain.flac` | main EN | plain | clear words (0.91); quiet start |
| `umka_v3_en_runner_up.flac` | main EN | cover, F#4 guide, strength 1.0 | slightly lower voice; some buzz |
| `umka_v3_ru_cover.flac` | main RU | cover, E4 guide, strength 1.0 | does not keep our tune (0.22) |
| `umka_v3_ru_plain.flac` | main RU | plain | clear words (0.89); quiet start, some buzz |
| `umka_v3_ru_drums.flac` | main RU | plain, **with drums** | only the start is quiet |
| `umka_v3b_en_cover.flac` | alternative EN | cover, E4 guide, strength 0.85 | our tune (0.51), lowest voice (E4); metallic ringing |
| `umka_v3b_en_plain.flac` | alternative EN | plain | 2 lines skipped |
| `umka_v3b_en_runner_up.flac` | alternative EN | cover, E4 guide, strength 0.85 | less ringing; clicks |
| `umka_v3b_ru_cover.flac` | alternative RU | cover, E4 guide, strength 0.7 | weak words and tune |
| `umka_v3b_ru_plain.flac` | alternative RU | plain | clear words (0.89), nothing skipped; quiet start |
| `umka_v3b_ru_runner_up.flac` | alternative RU | cover, E4 guide, strength 1.0 | weak words and tune |

Blind listening pack: `exp_output/song_spec/listening/final-v3-2026-12-21/`.
