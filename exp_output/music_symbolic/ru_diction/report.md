# Diction, pitch, reverb and "metallic" voice: symbolic route, RU and EN (2026-12-21)

Kirill's notes on the v1 finals: the Russian is very hard to understand; the voice is too high; too much echo
and reverb; the voice sounds metallic; the same applies to English. This study measured each of these, changed the
pipeline where the numbers supported it, and rebuilt the four songs from the Umka-only lyrics (`umka_v2` drafts).

## What Kirill should listen to, in order

Audio is git-ignored; the paths are relative to `exp_output/music_symbolic/`.

1. **Russian, v1 → v2.** `finals/umka_ru_v1_ru_s5_v1.flac` (old) then `finals/umka_ru_final_ru_s5.flac` (new: an
   octave lower, near-dry plate reverb, vocal 2 LU louder, slightly less tense voice). Judge the words, the echo
   and the height.
2. **Russian, another voice.** `finals/umka_ru_awata_voice_candidate_ru_s5_awata.flac`: the same v2 build sung by
   Awata Weak v3 ("mature" mode) instead of CHiAKi. On every measure this is the biggest single gain in
   intelligibility and the least metallic voice tried. It is a licence-clean candidate (see *Voices*).
3. **English, the same three.** `finals/umka_en_v1_en_s5_v1.flac`, `finals/umka_en_final_en_s5.flac`,
   `finals/umka_en_awata_voice_candidate_en_s5_awata.flac`. With CHiAKi, v2 helped en_S2 but not en_s5 (Whisper
   got worse on en_s5); Awata helped both.
4. **How low? (dry vocal only, no piano).** `ru_diction/audio/ru_s5__u2_t0.wav`, `__u2_t-5`, `__u2_t-7`, `__u2_t-9`,
   `__u2_t-12` (and the same for `en_s5__u2_t*`). `t0` is the v1 key (median A4); −5 is E4, the new default;
   −12 is a full octave down (median A3). The listening question: is −5 low enough, or should the default go to
   −7/−9 at some cost in buzz-free tone and diction?
5. **Other voices, dry, Russian.** `ru_diction/audio/ru_s5__v_awata_mature_t-5.wav`, `ru_s5__v_awata_dark_t-5.wav`,
   `ru_S3__v_oktyabrina_t-1.wav`, and the male voice an octave down `ru_s5__v_daisuke_std_t-12.wav` /
   `ru_s5__v_daisuke_powerful_t-12.wav` (**Daisuke is evaluation-only: commercial use needs the author's
   permission; its vocoder is CC-BY-NC**). English: `en_s5__v_awata_mature_t-5.wav`, `en_s5__v_daisuke_std_t-12.wav`,
   `en_S2__v_daisuke_std_t-12.wav`.
6. The two candidate songs, `finals/umka_ru_alt_candidate_ru_S3.flac` and `finals/umka_en_alt_candidate_en_S2.flac`,
   against their `*_v1` files.

Files in `ru_diction/audio/` without `u2_`, `c_` or `v_` in the name (`base`, `t-3`…`t-12`, `tenc±40`, `cons120v`,
…) were rendered from the **old lyrics** for the factor experiments. They are measurement material, not for
listening.

## Short answer

| | v1 (2026-12-20) | v2 (this study, default) |
|---|---|---|
| Key rule | the smallest shift that fits C4–A5 (medians A4/A4/F4/A#4) | shift whose median is nearest **E4** (`score.TESSITURA_MEDIAN = 64`), piano moves with it |
| Reverb | Freeverb room, vocal send −13 dB, ~2.5 s tail | **plate IR, RT60 1.0 s, 30 ms pre-delay, vocal send −21 dB** (`stages_audio.REVERB`) |
| Vocal over piano | +6 LU | **+8 LU** (`stages_audio.VOCAL_OVER_PIANO_LU`) |
| Voice | CHiAKi, no expression curves | CHiAKi, **tension −20** (`voice.DEFAULTS`) |
| Lyrics | named a person | Umka only (`data/song_spec/drafts/umka_v2/`) |

The per-line diction numbers (GigaAM CER / Whisper CER, lower is better; RU also the share of voiced consonants
heard voiced) for the finished songs:

| Song | Build | Dry: GigaAM / Whisper CER | Master: GigaAM / Whisper CER | Master: voiced (RU) or word-final consonants (EN), GigaAM |
|---|---|---|---|---|
| ru_s5 | v1 | 0.193 / 0.511 | 0.348 / 0.511 | 0.62 |
| ru_s5 | **v2** | 0.215 / 0.211 | 0.226 / 0.278 | 0.89 |
| ru_s5 | v2, Awata Weak | 0.115 / 0.100 | 0.163 / 0.137 | 0.93 |
| ru_S3 | v1 | 0.115 / 0.467 | 0.307 / 0.544 | 0.69 |
| ru_S3 | **v2** | 0.115 / 0.422 | 0.144 / 0.304 | 0.96 |
| en_s5 | v1 | 0.288 / 0.180 | 0.497 / 0.235 | 0.38 |
| en_s5 | **v2** | 0.281 / 0.316 | 0.444 / 0.398 | 0.39 |
| en_s5 | v2, Awata Weak | 0.105 / 0.102 | 0.108 / 0.096 | 0.82 |
| en_S2 | v1 | 0.244 / 0.288 | 0.741 / 0.363 | 0.17 |
| en_S2 | **v2** | 0.175 / 0.132 | 0.325 / 0.187 | 0.59 |

The built-in QC (Whisper turbo, whole lines from the master) agrees: master CER v1 → v2 ru_s5 0.502 → 0.240,
ru_S3 0.372 → 0.160, en_s5 0.286 → 0.301, en_S2 0.352 → 0.231; Awata ru_s5 0.141, en_s5 0.126.

What moved the numbers, by size:

1. **The voice.** Awata Weak (mature) at the same key cut Russian Whisper CER from 0.25 to 0.09 and English from
   0.29 to 0.12, with GigaAM agreeing (RU 0.159 → 0.144, EN 0.249 → 0.137). No setting of CHiAKi came close.
2. **The mix.** The v1 master lost a third of the dry vocal's diction (ru_s5 GigaAM CER 0.193 dry → 0.348
   master). The plate reverb alone brought the master to 0.230, the same as no reverb at all (0.222).
3. **The key, for Russian.** Lowering ru_s5 by 5 semitones (median E4) took GigaAM CER 0.193 → 0.126 and Whisper
   0.511 → 0.256; voiced consonants heard voiced 0.76 → 0.93. Further down (−7, −9, −12) was not better.
   ru_S3, already lower (F4), gained nothing measurable. English did not gain with CHiAKi either way.
4. **Expression curves, consonant timing, vowel and hint changes:** within the noise of the metric (±0.05 CER per
   song) or worse. Tension −20 was kept because it removes part of the metallic buzz at no measurable diction cost.

In the finished songs the vocal's 4–8 kHz harmonic-to-noise ratio (the "metallic" measure below) fell from 18.2 to
11.0 dB (ru_s5) and 18.5 to 13.6 dB (en_s5); Awata's builds measure 4.8 and 8.3 dB. The reverb tail on the vocal stem
300 ms after phrase ends fell from −10 / −13 dB to −36 dB.

The metallic sound is in CHiAKi's raw render, not in our chain: its voice is far too harmonic above 4 kHz
(18 dB harmonic-to-noise vs ~1.5 dB in a natural singing stem), and our chain leaves that unchanged. Singing lower
reduces it (18.6 → 14.7 dB at E4, 5.9 dB an octave down), tension −20 reduces it further (10.8 dB at E4), and Awata
Weak has 4.5 dB.

## Metric

### Why a new metric

Whisper on Russian singing hallucinates whole lines ("субтитры сделал …"), so a song-level Whisper CER mostly
measures hallucinations. The v1 QC used it only to catch gross failures. This study needed a metric that separates
renders by a few consonants.

### What it is

- **GigaAM v4 CTC** (Sber, MIT licence; `github.com/salute-developers/GigaAM`, saved under
  `docs/research/sources/2026-12-21-ru-diction/`), a Russian ASR trained on Russian speech. Installed outside the
  repo at `/home/newub/w/gigaam/` (`.venv2` reads torch from the ComfyUI venv through a `.pth` file; nothing is
  installed into ComfyUI). It is a Russian model; on English it is a rough second
  opinion and Whisper the first.
- **Whisper large-v3** (faster-whisper, CUDA) as the second ASR, language forced.
- **Per line, on score-aligned clips.** Each lyric line is cut from the render using the build's own tempo map
  (line start − 0.3 s to line end + 0.6 s) and transcribed alone. CER and WER are pooled over the lines of a song
  (character errors summed over characters); a line's errors are capped at its length so one repetition loop
  (Whisper wrote "и и и …" 70 times once) cannot dominate.
- **Russian voiced-consonant score** (`probes/diction_metrics.py`): every б в г д ж з that Russian pronounces
  voiced (not word-final, not before a voiceless consonant; one-letter prepositions join the next word) is located
  in the transcript by Levenshtein alignment and counted as heard voiced, devoiced (its voiceless pair) or other.
- **English consonant scores**: the reference and the transcript are mapped to CMUdict phones and aligned; reported
  are the share correct of voiced obstruents, word-final consonants, plosives and vowels.

### Validation

| Audio | GigaAM CER | GigaAM voiced | Whisper CER |
|---|---|---|---|
| Natural Russian speech (GigaAM's example clip) | 0.013 | 14/14 | 0.000 |
| ACE-Step Russian reference (best of 16), whole file | 0.137 | 0.93 | 0.556 (long-form, unusable) |
| v1 ru_s5 master, whole file | 0.256 | 0.66 | — |
| v1 ru_S3 master, whole file | 0.237 | 0.83 | — |
| v1 ru_s5 dry vocal, whole file | 0.181 | — | — |
| v1 ru_S3 dry vocal, whole file | 0.119 | 0.97 | — |
| ACE-Step English reference, whole file | 0.18 | — | 0.166 |
| v1 en_s5 / en_S2 master, whole file | 0.32 / 0.70 (ASR failure) | — | 0.218 / 0.27 |

The metric ranks the ACE reference above our songs, as Kirill heard it, and natural speech near perfect. Renders
are deterministic (two identical configurations gave identical numbers to the third decimal), so differences are
not render noise; but changing two lyric lines or the tempo map moves a song's CER by up to ±0.05, which is the
practical noise floor for a single song. Decisions below use both songs of a language and both ASRs.

## Russian

Experiments were run on the dry vocal (vocal stage only, the v1 build's tempo map), one factor at a time, on
ru_s5 and ru_S3. Old-lyric runs compare with `base` (the v1 render reproduced exactly); v2-lyric runs (`u2_`, `c_`,
`v_`) compare with `u2_t-5` / `v_chiaki_t-*` at the same key.

### Error pattern

GigaAM's errors on v1 were mostly voiced consonants heard voiceless and merged words: «в темных залах музея» →
«в темных залах нажи…», «в такт» → «втет», «кот и» → «коти», «ноктюрн Шопена» → «накчан шапена»; and vowel colour
in long notes. Whisper added
hallucinated lines on top. The ACE reference makes the same kind of errors, less often.

### Transposition (ru_s5 / ru_S3; GigaAM CER / Whisper CER / voiced)

| Shift (median) | ru_s5 | ru_S3 |
|---|---|---|
| 0 (A4 / F4) | 0.193 / 0.511 / 0.76 | 0.115 / 0.467 / 1.00 |
| −3 | 0.196 / 0.356 / 0.83 | 0.170 / 0.463 / 0.93 |
| **−5 (E4 / C4)** | **0.126 / 0.256 / 0.93** | 0.159 / 0.326 / 0.97 |
| −7 | 0.204 / 0.333 / 0.86 | 0.241 / 0.422 / 0.93 |
| −9 | 0.193 / 0.356 / 0.93 | 0.193 / 0.407 / 0.90 |
| −12 (A3 / F3) | 0.159 / 0.263 / 0.93 | 0.222 / 0.356 / 0.86 |

v2 lyrics, ru_s5: t0 0.196 / 0.507, −5 0.159 / 0.248, −7 0.226 / 0.352, −9 0.159 / 0.281, −12 0.200 / 0.285.

A median of E4 is where both ASRs agree ru_s5 is clearest; ru_S3 sits at F4 already and the rule moves it one
semitone. Notes below G3 appear only at −9 and −12 (ru_s5 lowest note G3 at −12; ru_S3 F3 at −12); CHiAKi's
readme gives C3–G5 as its range, so no note was out of range, but the −12 renders sound thinner at the bottom.

### Factors at the v1 key (GigaAM CER / Whisper CER / voiced)

| Factor | ru_s5 | ru_S3 | Verdict |
|---|---|---|---|
| base | 0.193 / 0.511 / 0.76 | 0.115 / 0.467 / 1.00 | |
| tension −40 | 0.252 / 0.348 / 0.76 | 0.133 / 0.430 / 1.00 | GigaAM worse, Whisper better: no |
| tension +40 | 0.259 / 0.437 / 0.69 | 0.196 / 0.359 / 0.83 | worse |
| breathiness +30 | 0.241 / 0.474 / 0.76 | 0.141 / 0.348 / 0.97 | worse |
| breathiness −30 | 0.241 / 0.385 / 0.72 | 0.148 / 0.281 / 0.97 | mixed |
| gender +20 (formants down) | 0.200 / 0.511 / 0.72 | 0.130 / 0.407 / 0.93 | no change |
| gender −20 | 0.267 / 0.433 / 0.79 | 0.156 / 0.396 / 0.93 | worse |
| speed 70 (slower consonants) | 0.219 / 0.381 / 0.79 | 0.141 / 0.393 / 0.93 | no gain |
| speed 130 | 0.222 / 0.437 / 0.72 | 0.130 / 0.315 / 0.97 | no gain |
| voiced consonants ≥120 ms | 0.185 / 0.437 / 0.79 | 0.141 / 0.393 / 0.93 | no gain |
| voiced consonants ≥160 ms | 0.244 / 0.548 / 0.72 | 0.178 / 0.430 / 0.76 | worse |
| all consonants ≥120 ms | 0.222 / 0.374 / 0.69 | 0.178 / 0.263 / 0.90 | worse on GigaAM |
| unreduced vowels | 0.189 / 0.363 / 0.76 | 0.215 / 0.452 / 0.72 | worse on ru_S3 |
| no stress hints | 0.207 / 0.470 / 0.83 | 0.137 / 0.278 / 0.97 | GigaAM slightly worse, Whisper better |

Velocity (`vel`) and voicing (`voic`) could not be tested: CHiAKi has no voicing embedding, and OpenUtau's
DiffSinger renderer ignores note velocity for a bank whose oto has no pre-utterance. Consonant length was changed
through phoneme offsets (`UPhonemeOverride.offset`, the only timing handle OpenUtau exposes): the consonant cluster
before a vowel starts earlier and the previous vowel keeps at least 55 % (and 70 ms).

### Combinations at the new key (v2 lyrics)

| Setting (E4) | ru_s5 | ru_S3 (one semitone down) |
|---|---|---|
| CHiAKi, no curves | 0.159 / 0.248 / 0.93 | 0.133 / 0.444 / 0.93 |
| tension −20 (**default**) | 0.170 / 0.322 / 1.00 | 0.119 / 0.437 / 1.00 |
| tension −40 | 0.244 / 0.311 / 0.82 | 0.141 / 0.404 / 0.96 |
| tension −20 + voiced consonants ≥120 ms | 0.230 / 0.319 / 0.89 | 0.170 / 0.374 / 1.00 |

Tension −20 is neutral for diction across the two songs (GigaAM 0.146 → 0.145 pooled, Whisper 0.346 → 0.380, both
within the per-song noise) and voiced consonants are all heard voiced; it was kept for the timbre (below).

### Mix

ru_s5, the v1 dry vocal remixed (GigaAM CER / voiced; Whisper CER), per line on the master:

| Mix | GigaAM | Whisper |
|---|---|---|
| dry vocal alone | 0.193 / 0.76 | 0.511 |
| v1: Freeverb, send −13 dB, +6 LU (reproduced) | 0.348 / 0.62 | 0.511 |
| plate RT60 1.0 s, 30 ms pre-delay, send −21 dB | 0.230 / 0.83 | 0.359 |
| same, send −26 dB | 0.226 / 0.83 | 0.344 |
| same, send −21 dB, vocal +8 LU (**default**) | 0.230 / 0.83 | 0.307 |
| no reverb | 0.222 / 0.83 | 0.348 |

The reverb tail measured 300 ms after phrase ends on the vocal stem: −10 to −13 dB in v1, −37 dB with the plate at
−21 dB. On the master the remaining tail is the piano's sustain pedal (−5 to −7 dB), not reverb.

## English

### Error pattern

Whisper's errors on v1 English were vowel colour on long notes (halls → holes, keys → kiss), lost word-final
consonants (rest → ress, alive → a life), and plosive confusions (code → cold/golden, keys → teeth/geese). Pooled
over both songs, v1 dry: GigaAM 0.266, Whisper 0.234; Whisper word-final consonants 0.81, plosives 0.76,
vowels 0.78.

### Transposition (en_s5 / en_S2; GigaAM CER / Whisper CER / GigaAM word-final consonants)

| Shift (median) | en_s5 | en_S2 |
|---|---|---|
| 0 (A4 / A#4) | 0.288 / 0.180 / 0.62 | 0.244 / 0.288 / 0.62 |
| −3 | 0.230 / 0.265 / 0.70 | 0.169 / 0.215 / 0.66 |
| −5 (E4 / F4) | 0.241 / 0.273 / 0.62 | 0.180 / 0.224 / 0.70 |
| −7 | 0.183 / 0.288 / 0.68 | 0.244 / 0.203 / 0.57 |
| −9 | 0.224 / 0.247 / 0.64 | 0.186 / 0.157 / 0.70 |
| −12 | 0.201 / 0.212 / 0.68 | 0.177 / 0.209 / 0.64 |

v2 lyrics, en_s5: t0 0.278 / 0.211, −5 0.249 / 0.287, −7 0.181 / 0.275, −9 0.231 / 0.251, −12 0.190 / 0.193.

GigaAM prefers every lowered key; Whisper, the better English ASR, is flat or worse on en_s5 and better on en_S2.
The E4 rule was applied to English too because Kirill asked for a lower voice and diction does not get worse on
balance, but this is **not** a measured diction gain for English with CHiAKi.

### Factors

| Setting | en_s5 | en_S2 |
|---|---|---|
| no stress hints (v1 key) | 0.302 / 0.195 | — |
| tension −20 at E4 | 0.205 / 0.281 | 0.184 / 0.257 |
| tension −40 at E4 | 0.301 / 0.275 | 0.231 / 0.120 |
| consonants ≥120 ms | render failed (see *Remaining problems*) | — |

The CMUdict hint path on/off is the "no stress hints" row: no gain. Word-final consonant lengthening could not be
tested: the offsets pushed two English phonemes into negative length and OpenUtau refused the project.

### Mix

en_s5, v1 dry vocal remixed (GigaAM CER / Whisper CER): v1 Freeverb 0.497 / 0.235; plate −21 dB 0.442 / 0.177;
plate −26 dB 0.401 / 0.189; plate −21 dB at +8 LU 0.381 / 0.177; at +10 LU 0.346 / 0.192; dry 0.363 / 0.198.

## Metallic voice

`probes/timbre.py`, on frames where the dry vocal is voiced. `HF HNR` is the harmonic-to-inharmonic energy ratio in
4–8 kHz (a natural voice has breath noise there; a buzzy vocoder voice is all harmonics); `HF ratio` is 4–8 kHz
energy against 0.3–4 kHz.

| Render | HF HNR dB | HF ratio dB |
|---|---|---|
| YuE (natural-sounding singing stem), RU / EN | 1.2 / 1.5 | — |
| CHiAKi ru_s5 v1 key | 18.6 | −21.3 |
| CHiAKi ru_s5 −5 / −7 / −9 / −12 | 14.7 / 10.3 / 7.4 / 5.9 | −19.4 … −20.6 |
| CHiAKi ru_s5 −5, tension −20 (**v2**) | 10.8 | −21.4 |
| CHiAKi ru_s5 v1 key, tension −40 / +40 | 8.9 / 21.6 | −26.7 / — |
| CHiAKi en_s5 v1 key / −5 / −12 | 18.7 / 17.9 / 5.8 | −22.1 / −21.9 / −22.6 |
| CHiAKi en_s5 −5, tension −20 (**v2**) | 13.4 | −24.2 |
| Awata Weak mature, ru_s5 / en_s5 at E4 | 4.5 / 8.2 | −28.1 / −29.9 |
| Awata Weak dark, ru_s5 | 2.9 | −29.6 |
| Daisuke std / mature / powerful, ru_s5 octave down | 7.3 / 13.0 / 12.1 | −23.7 / −24.7 / −23.4 |

Where it comes from: the raw OpenUtau render already measures 18 dB; our chain (EQ, compression, de-esser) gives
18.2 dB; the master's long-term spectrum shows no fixed resonances (its peaks move with the sung notes, so they are
harmonics, not comb-filter ringing from Freeverb). The cause is CHiAKi's vocoder output at high pitch. Part of the
pitch trend is the metric itself (at lower f0 the harmonics are denser, so more of the band counts as harmonic
spacing), but the ordering of voices at the same key does not depend on that.

## Voices

Full survey with sources: `voice_survey.md` (subagent; 66 sources saved under
`docs/research/sources/2026-12-21-ru-diction/`). Measured here, dry vocal at the same key (GigaAM / Whisper CER):

| Voice | Licence for a released song | RU (ru_s5, E4) | EN (en_s5, E4) |
|---|---|---|---|
| CHiAKi v1.8.1 (current) | commercial use allowed, credit "Vocal: CHiAKi (DiffSinger)" | 0.159 / 0.248 | 0.249 / 0.287 |
| **Awata Weak v3**, mature (female, darker mode) | "Commercial Use of Voicebank Allowed: Yes", no other terms; OpenVPI vocoder frees output | **0.144 / 0.093** | **0.137 / 0.120** |
| Awata Weak v3, dark | same | 0.141 / 0.107 | — |
| Oktyabrina v1.1 (female) | voicebank commercial yes, but its vocoder is CC-BY-NC 4.0: **not clean** | ru_S3: 0.189 / 0.093 | 0.140 / 0.184 |
| Daisuke v114.1 std (male, octave down) | **needs the author's permission**; vocoder CC-BY-NC: evaluation only | 0.093 / 0.167 | 0.126 / 0.088 |
| Daisuke powerful / mature | same | 0.081 / 0.130 / 0.137 / 0.215 | — |

ru_S3 at E4 (one semitone down): CHiAKi 0.133 / 0.444, Awata mature 0.093 / 0.093, Daisuke (octave down)
0.126 / 0.067. en_S2: CHiAKi 0.216 / 0.225, Daisuke 0.094 / 0.047.

No licence-clean English-native lower voice and no male Russian voice with a clean licence was found. SoulX-Singer
(Apache-2.0) has no Russian and was not tried (out of scope by the coordinator's ruling).

The candidate voicebanks are unpacked only in an evaluation data dir,
`/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/` (zips and checksums in
`/home/newub/w/openutau/singers-candidates/`); the pipeline uses it when `OU_XDG_DATA` points there. The main
OpenUtau install was not changed.

## Decisions applied to the pipeline

- `scripts/music_symbolic/score.py`: `TESSITURA_MEDIAN = 64` (E4) and `choose_transpose(..., target_median)`, the
  shift whose vocal median is nearest the target among the shifts that fit the range (down on a tie);
  `--tessitura none` restores the v1 rule, `--tessitura N` sets another median. New keys: ru_s5 −12 (was −7),
  en_s5 −10 (−5), ru_S3 −1 (0), en_S2 −6 (0). The piano is transposed with the voice; the accompaniment voicing got
  a fallback ladder so low keys keep the left hand under the melody (`accomp.py`).
- `scripts/music_symbolic/stages_audio.py`: plate reverb (`plate_ir`, `REVERB`), `--reverb freeverb` restores v1;
  `VOCAL_OVER_PIANO_LU = 8.0`; the vocal stage takes `--voice-config` (`voice.py`) and renders in three passes
  (phonemes, optional hint rewrite, final render with an edits file); `singer_dir` finds any installed singer by name.
- `scripts/music_symbolic/voice.py` (new): `VoiceSettings` (expression curves, per-note voice colour, consonant
  lengthening, unreduced vowels, hints on/off, singer) and `DEFAULTS = tension −20` for both languages.
- `scripts/music_symbolic/ou_headless/Program.cs`: `--edits FILE.json` (constant expression curves, per-note
  expressions, phoneme offsets); phoneme indices in the phoneme dump.
- `scripts/music_symbolic/qc.py`: the master click gate ignores clicks that fall on a stop/affricate release or a
  breath onset (from OpenUtau's phoneme timing). With a drier, louder vocal, three к/ть/т releases in ru_s5 crossed
  the click detector (they were in the v1 render too, masked by reverb); they are consonants, not clicks. A release
  that starts more than 150 ms before the click (two т in ru_S3, one "st" in en_s5) still counts, within the gate of 2.
- `scripts/music_symbolic/stress.py`: "umka" → AH1 M K AH0 in the English lexicon; Russian «Умка» was already stressed
  on the first syllable.
- `scripts/music_symbolic/collect.py`: v2 finals from the `umka_v2` drafts, the v1 builds kept as `<song>_v1` and
  collected for A/B as `*_v1_*`, the Awata voice candidates, credits for Awata.
- `exp_output/music_symbolic/reproduce.sh` rebuilds from the `umka_v2` drafts.
- Tests: `tests/music_symbolic/test_voice.py` (new) and `test_symbolic.py` (the song fixture now covers the default
  tessitura, the v1 rule and a forced low median). `tests/music_symbolic`: 146 passed; `tests/music_spec`: 82 passed.

The finals stay with CHiAKi: its licence is the one already cleared, and changing the singer is Kirill's call. The
Awata builds are there for that decision.

## Remaining problems

- **English with CHiAKi is only partly clearer in v2.** en_S2's master improved a lot (GigaAM 0.741 → 0.325, Whisper
  0.363 → 0.187), mostly from the drier mix; en_s5's did not (Whisper 0.235 → 0.398, lines like "code and music" →
  "couldn't use it" at the lower key). The voice is the lever for English: Awata's en_s5 master is at 0.108 / 0.096.
- **Russian ru_S3** was already near its best; v2 changes it little.
- Consonant lengthening through phoneme offsets broke two English phonemes (en_s5 «alive» /v/, «let» /t/) in one
  run; it is off by default, but `voice.consonant_offsets` needs a guard against pushing a phoneme past the previous
  one's start before it is used for English.
- Whisper still hallucinates on some Russian lines; GigaAM is the metric to trust for Russian.
- The −12 (octave) renders have the least buzz but sound thin at the bottom and were not clearer than −5.
- Long pauses between lines (Kirill's note on the ACE reference) were out of scope here.

## Implications for an ACE guide

ACE-Step stays the generator; if a CHiAKi + Pianist Transformer render guides ACE (cover mode), these findings
carry over to the guide:

- Render the guide at a **median around E4** (or lower). Above that, CHiAKi's consonants devoice and its buzz rises;
  a guide in that range hands ACE the same faults.
- Make the guide **dry**: no reverb, or the 1 s plate at −21 dB at most. Reverb in the v1 master cost a third of
  the diction; a wet guide would also hand ACE a room to copy.
- The **metallic quality is in CHiAKi's vocoder** above 4 kHz. If ACE copies timbre from the guide, either low-pass
  the guide's vocal (the words live below 4 kHz) or use **Awata Weak** for the guide, which measured 4.5 dB
  against CHiAKi's 15–19 dB and was the clearest voice for both languages.
- Tension −20 is a cheap way to take some buzz out of a CHiAKi guide without losing words.
- The per-line metric (`probes/asr_score.py` + `diction_metrics.py`, GigaAM for Russian, Whisper for English) can
  score ACE takes against the drafted lyrics the same way, line by line.

## Files

All under `exp_output/music_symbolic/ru_diction/` unless a path is given.

- `report.md` (this), `progress.md`, `voice_survey.md`, `voice_survey_progress.md`, `tables.md` (every run, pooled
  and per song).
- `probes/`: `diction_metrics.py` (CER/WER, voiced-consonant and English consonant scores, line location),
  `asr_score.py` (GigaAM/Whisper per-line scorer), `variant.py` (re-render the vocal stage with a setting),
  `remix.py` (re-mix with a reverb/balance), `final_meta.py` (register a finished build for scoring), `table.py`,
  `timbre.py`, `chain_only.py`, `ltas_peaks.py`, `calib.py`, `run_batch.sh`, `awata_builds.sh`, the batch specs
  `batch_*.txt` and their logs, `timbre_*.json`, `calib_*.json`, `awata_mature.json`.
- `runs/<song>/<variant>/`: per-run `variant.json`, `asr_gigaam.json`, `asr_whisper.json`, logs, OpenUtau files
  (audio git-ignored).
- `audio/`: dry vocals for every run, `ref_natural_ru_speech_gigaam_example.wav` (git-ignored).
- Builds: `exp_output/music_symbolic/{ru_s5,en_s5,ru_S3,en_S2}` (v2), `*_v1` (v1, unchanged copies),
  `ru_s5_awata`, `en_s5_awata`; `finals/` refreshed by `collect.py`.
- Outside the repo: `/home/newub/w/gigaam/` (GigaAM clone and venv), `/home/newub/w/openutau/xdg-data-cand/`
  (evaluation OpenUtau data dir with Awata, Daisuke, Oktyabrina), `/home/newub/w/openutau/singers-candidates/`,
  `/home/newub/w/openutau/harness-artifacts-diction/` (a second harness build).
