# ACE-Step 1.5 word stress: the melody sets it, and an acute mark helps only in cover mode

Date: 2026-12-20. ACE-Step 1.5 turbo AIO on a local ComfyUI (:8202), with the same settings as
`exp_output/ace_aas/scripts/run_generation.py`. Archive: this folder. Russian is the focus. The English results are
inconclusive (see *English*).

## Answer

1. **ACE has no stress input.**
   - Lyrics reach the DiT only as Qwen BPE token embeddings, and an 8-layer lyric encoder learns from those. There is no g2p, phoneme or stress step.
   - Any mark in the text is just more tokens. It matters only if ACE learned it from its training lyrics.
2. **The melody decides stress.**
   - In text2music the 5 Hz LM writes the melody. It puts the lexical stress on the prominent (long or high) note of a word-internal syllable only **0.53** of the time [0.48, 0.60], which is chance for two syllables.
   - In cover mode ACE copies the guide's timing and pitch.
   - A guide with the accents in the right places gives lexically correct prominence **0.51** of the time with plain text and **0.73** [0.64, 0.83] with acute text.
   - A guide with wrong accents does not make ACE sing the stress wrong in a clean way. ACE mumbles: lyric recall falls from 0.36 to 0.16.
3. **Text marks, measured in text2music (Russian, 15 seeds):**
   - **Acute (U+0301), CAPS, latin without acute:** no effect.
   - **Doubled stressed vowel:** helps stress (0.70 [0.63, 0.76]) but costs intelligibility (ASR recall 0.72 → 0.53).
   - **Latin with acute:** helps stress (0.65) but costs a lot of intelligibility (recall 0.40).
   - **'+' and hyphenation:** hurt (0.39, 0.25 on 5 seeds).
   - **ё instead of е:** no measurable difference. Keep ё anyway.
4. **In cover mode acute text roughly doubles recognisable words.** With the right guide, recall goes from 0.36 to 0.57 over 12 seeds, and acute was ahead or equal on 10 of the 12. It also raises stress correctness to 0.73.

   The likely mechanism: the accent splits the word into more tokens (`замо́к` → ` зам|о|́|к`), so the lyric tokens line up better with the guide's notes [inference]. Hyphenation, which also splits words, gives 0.44 recall and 0.68 stress on 6 seeds.

**Recommendation for the pipeline:**
- **Cover mode (the production path):**
  - The guide puts every stressed syllable on a long and/or high note on a strong beat.
  - The lyric file goes to ACE in `acute` mode: `scripts/music_spec/ace_lyrics.py:to_ace_lyrics(text, "acute")`.
- **Text2music:**
  - Use `plain` (or `acute`, which is neutral there).
  - Use `lengthen` only on single problem words (`only={...}`), after listening.
- **Never feed ACE** the '+' marks, hyphenated syllables or romanised Russian.

## How ACE turns lyrics into tokens (code)

Paths: ComfyUI at `~/w/ComfyUI`; upstream clone `docs/research/sources/2026-12-20-music-pipeline-arch/repos/ACE-Step-1.5` @2e59c9d.

- **Lyric prompt.**
  - The lyrics are wrapped as `# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|><|endoftext|>` (`comfy/text_encoders/ace15.py:262, 268`).
  - Upstream does the same (`acestep/core/generation/handler/prompt_utils.py:27-29`, `conditioning_text.py:137-146`).
  - The language code appears only in that header (`ace15.py:233, 268`).
- **Tokenizer.**
  - `Qwen2Tokenizer` from `comfy/text_encoders/qwen25_tokenizer` (`ace15.py:186-188`; `anima.py:8-11`).
  - Its only normalisation is the tokenizer's own NFC. There is no lowercasing, transliteration, g2p or stress handling, in ComfyUI or upstream.
  - Upstream `grep` for g2p/phoneme/pinyin/stress in `acestep/` finds nothing on the lyric path.
- **Embeddings.**
  - The lyric tokens go through the Qwen3-0.6B **embedding table only**, layer `[0]` (`ace15.py:346-349`). Upstream uses `embed_tokens` (`conditioning_embed.py:76-79`).
  - Then the DiT's 8-layer lyric encoder runs (`comfy/ldm/ace/ace_step15.py:543-546, 582-592`).
  - A mark therefore has no meaning from a pretrained LM. Only the encoder, trained on ACE's lyrics, can give it one.
- **The 5 Hz LM** that plans the melody also sees the raw lyrics in its prompt (`ace15.py:266`). In text2music that is where rhythm, and so stress, is decided. In cover mode the LM is off (`generate_audio_codes=False`) and the guide's codes replace it.
- **What the tokenizer does with each mark** (`scripts/tokenize_variants.py` → `logs/tokenize_variants.json`):

  | Input | Tokens |
  |---|---|
  | `замок` | 2 tokens |
  | `замо́к` | ` зам` `о` `́` `к`: U+0301 survives as its own token, id 53839 |
  | `за́мок` | ` за` `́` `м` `ок` |
  | е + U+0308 | NFC turns it into `ё` |
  | `проснётся` | 4 tokens, against 3 for `проснется` |
  | `зам+ок` | the `+` survives |
  | `за-мок` | the `-` survives |
  | `замОк` | CAPS survives |
  | `замоок` | repeated vowels survive |
  | `zamók` | the Latin `ó` is one precomposed token, the same letter Spanish or Portuguese lyrics would use |
- **Docs and paper.**
  - Paper arXiv 2602.00744 §2.3: during training, 50 % of non-Roman lyrics were romanised into "phonemic representations".
  - Upstream `docs/en/Tutorial.md`, "Lyric Text Writing Tips": UPPERCASE means intensity or shouting, and repeated vowels lengthen a sound ("unstable"). There is nothing on stress.
  - Upstream issue #817 (maintainer): "best workaround remains using alternative spellings that phonetically approximate"; inline IPA "disrupts the flow".
  - Issue #356: Russian lyrics don't fit the music. Issue #450: no way to fix one mispronounced word.
  - A comparable TTS model, OmniVoice (issue #65), ignores U+0301 for Russian.
  - Sources are saved in `docs/research/sources/2026-12-21-ace-stress/`. The GitHub API search under the old org name failed with 422, which is logged.

## Test material

- **Text path.** `lyrics/stress_test.ru.txt` and `.en.txt`, in our format: 6 lines of about 7 syllables, with everyday trap words.
  - Russian: У́мка, экра́н, огни́, звони́т, замо́к/за́мок, музе́й, проснётся, двери́, ви́сит, горе́, телефо́н.
  - English: record (noun and verb), museum, present (noun and verb), Umka, beside.
  - There are no "Sentinel"/"Player" words, per Kirill.
  - The variants come from `scripts/variants.py`, and `scripts/gen_text.py` renders them: 58 s, the duration rule, plus the AAS node.
- **Melody path.** `scripts/make_cover_guides.py` builds two CHiAKi-sung guides per language from the same words, with chords in a 2-bar intro and steady accompaniment. The two guides have the same note durations per word, the same line length and the same chords.
  - **right:** every stressed syllable gets the dotted-quarter, higher note.
  - **wrong:** that note moves to an unstressed syllable, and the '+' marks move with it, so CHiAKi's vowel reduction is wrong too.
  - Rendering uses a git-archive snapshot of HEAD's symbolic build (`symbolic_head/`). The perform stage is skipped, the tempo is a flat 65 bpm, and the live `scripts/music_symbolic` is untouched.
  - Side finding: CHiAKi's own Russian g2p mis-stresses замо́к, двери́, ви́сит and горе́. The build's '+' overrides fix them.
  - `scripts/gen_cover.py` runs the cover takes: our `AceStepCoverControl` node at strength 1.0, timbre none, LM off. Both guides get the same lyric text.

## Measurement: the stress probe and its validation

`scripts/probe.py`, one take at a time:
1. Separate the vocal (Mel-Band RoFormer via `scripts/music_eval/audio.separate`, cached in `audio/cache/`).
2. Force-align the known text with torchaudio MMS_FA: romanised characters, 20 ms frames, a star token between lines.
3. Find each syllable's nucleus onset.
4. Per syllable, measure:
   - the inter-onset interval, capped where the voice stops for more than 80 ms;
   - loudness;
   - torchcrepe pitch.
5. Prominent syllable = argmax of z(dur) + 0.5 z(loud) + 0.5 z(f0) within the word.

**Validation on sung audio with known note timing** (`scripts/validate_probe.py` → `results/probe_validation.json`). The CHiAKi guides and the Umka v2 CHiAKi stems give onset errors with a median of 8-26 ms. The probe finds the long note as shown below.

| Audio | Long notes found | Onsets within 100 ms |
|---|---|---|
| ru_right guide, dry | 16/16 | 97 % |
| ru_right guide, separated from the mix | 16/16 | 97 % |
| ru_wrong guide, dry | 15/15 | |
| ru_wrong guide, separated from the mix | 14/14 | |
| en guides | 7/7 to 8/8 | |
| Umka RU stem | 6/6 | |
| Umka EN stem | 2/3 | |

So the probe measures *prosodic prominence* (long, loud, high), not vowel quality. A take that keeps the unstressed vowel reduced but sings it long is scored "wrong" [limitation].

**Validation on ACE output**, where the true timing is unknown:
- A second CTC aligner failed on the guides. GigaAM's raw head drifted by up to ±9 s, and wav2vec2-EN put long vowels about 0.7 s late. Both are disabled (`probe.align2`, documented).
- Instead, word-timed ASR runs on the vocal chunks: GigaAM v4_ctc for Russian, Whisper large-v3 for English (`scripts/asr_words.py`). `scripts/crosscheck.py` compares it with the probe. In text2music takes, where the ASR heard the word, its onset is within 0.35 s of the MMS onset in 86 % of cases (median lag 0.11 s).
- **Measured words** are the *verified* ones: the ASR heard the word within 0.35 s of the probe's onset. That is 962 of 2190 word slots in the text takes and 248 of 1164 in the cover takes. Tables using the looser MMS-confidence filter are in `results/tables_conf.md`; the conclusions are the same.
- *Lyric recall* is the share of the lyric's words that the ASR heard anywhere (fuzzy match ≥ 0.75). It is the intelligibility cost of each marking.
- A bias to keep in mind: only words sung recognisably are measured. A variant that garbles words gets fewer measured words, as the measured/all column shows.

## Results

### Text path (Russian, verified words)

- **inner** = a word that is not last in its line. Line-final syllables are stretched whatever their stress, so the inner column is the cleaner one.
- **Recall** = ASR lyric recall, per take.
- 90 % CIs come from a take-level bootstrap.
- Chance is about 0.5.

| Variant (seeds) | Measured / all | Correct, inner [90 % CI] | Correct, final | Traps (inner) | Recall | AAS line coverage |
|---|---|---|---|---|---|---|
| plain (15) | 184/270 | **0.53** [0.48, 0.60] | 0.76 | 0.57 | **0.72** | 0.84 |
| plain_e, ё→е (5) | 65/90 | 0.47 [0.33, 0.60] | 0.61 | 0.52 | 0.68 | 0.90 |
| acute U+0301 (15) | 184/270 | 0.56 [0.52, 0.61] | 0.72 | 0.63 | 0.73 | 0.73 |
| caps on syllable (15) | 104/270 | 0.53 [0.42, 0.62] | 0.58 | 0.59 | 0.45 | 0.64 |
| plus '+' (5) | 32/90 | 0.39 [0.29, 0.50] | 0.56 | 0.50 | 0.36 | 0.68 |
| lengthen, doubled vowel (15) | 123/270 | **0.70** [0.63, 0.76] | 0.63 | 0.71 | 0.53 | 0.67 |
| hyphen syllables (5) | 35/90 | 0.25 [0.06, 0.48] | 0.64 | 0.50 | 0.52 | 0.67 |
| respell, akanye (5) | 61/90 | 0.52 [0.41, 0.64] | 0.68 | 0.61 | 0.74 | 0.83 |
| latin_acute, zamók (15) | 101/270 | 0.65 [0.55, 0.73] | 0.66 | 0.77 | 0.40 | 0.59 |
| latin_plain, zamok (15) | 63/270 | 0.55 [0.45, 0.66] | 0.47 | 0.65 | 0.24 | 0.80 |

- The round-1 values with 5 seeds were noisier. Acute looked like 0.59 and latin_acute like 0.82; both shrank with 15 seeds.
- Romanisation helps only together with the acute: latin_plain is at chance. So the Latin accented vowel is read as a stress mark, probably learned from Spanish, Portuguese or Italian lyrics [inference]. It still costs too much intelligibility.

### Melody path (cover mode; Russian, verified words)

| Guide, text (seeds) | Measured / all | Lexically correct [90 % CI] | Recall | Voiced recall* | Pitch within 50 c* |
|---|---|---|---|---|---|
| right, plain (12) | 61/216 | 0.51 [0.45, 0.58] | 0.36 | 0.42-0.76 | 0.57-0.74 |
| right, **acute** (12) | 105/216 | **0.73** [0.64, 0.83] | **0.57** | | |
| right, hyphen (6) | 28/108 | 0.68 [0.55, 0.88] | 0.44 | | |
| wrong, plain (6) | 11/108 | 0.55 (follows guide 0.45) | 0.16 | 0.32-0.44 | 0.40-0.63 |
| wrong, acute (6) | 25/108 | 0.40 (follows guide 0.44) | 0.31 | | |
| right, plain, cover strength 0.5 (6) | 6/108 | - | 0.08 | | |
| wrong, plain, cover strength 0.5 (6) | 4/108 | - | 0.06 | | |

\* `scripts/cover_adherence.py`, seeds 1-6, plain text only. These two columns compare the take's separated vocal with the guide's dry vocal:
- **Voiced recall** = P(the take is voiced | the guide is voiced).
- **Pitch within 50 c** = the share of frames voiced in both whose pitch is within 50 cents, octave-folded.

ASR word times confirm that ACE sings the words at the guide's times when it sings them (`logs/asr_words.jsonl`).

**Reading.**
- **ACE copies the guide's rhythm and pitch, so the guide is the stress lever.** With wrong accents in the guide, ACE neither follows them cleanly (0.44-0.45) nor fixes them. It sings less and garbles more.
- **Cover strength 0.5 is no way out.** The second, text2music half of the steps washes out the words (recall 0.06-0.08).
- **The best cell is a right guide plus acute text.**

### English

- ACE garbled this English test lyric in most takes. ASR heard different words, e.g. "the old moon still sleeps …".
- Whisper word times are too loose (±0.5 s) to verify syllable onsets: only 1-4 verified words per variant.
- The MMS-confidence table (`results/tables_conf.md`) has 6-20 words per variant, all near chance. No English conclusion.
- The English converter default is `plain`. A Latin acute composes into a precomposed letter (é), so it is a different input from the Russian U+0301 one.

## Recommendation

1. **Cover guide (main lever).**
   - Every polysyllabic word's stressed syllable gets the longest note of the word, preferably also the highest, and on a strong beat. Unstressed syllables get short notes before the beat.
   - Line-final unstressed syllables (проснётСЯ) should not get the long held note either. ACE stretches the last syllable of a line anyway (final-word "correct" rates 0.6-0.76 mostly reflect final-stressed words).
   - A guide that misplaces a stress makes ACE garble the whole neighbourhood. It does not just shift the accent.
   - The CHiAKi vocal must be rendered with the right '+' overrides, since its own g2p mis-stresses common words.
2. **Lyric text into ACE.**
   - Convert the '+'-marked file with `scripts/music_spec/ace_lyrics.py`:
     - `to_ace_lyrics(text, "acute")` in Russian cover mode;
     - `"plain"` in English and in text2music.
   - Keep ё.
   - Never pass '+', '-' syllable splits, CAPS or romanised Russian. `lengthen` is a per-word last resort for text2music (`only={"замок"}`).
3. **Check by ear.** The probe measures prominence, not vowel quality. Kirill's listening (below) is the final arbiter on whether acute-in-cover sounds better.

## What Kirill should listen to

All files are in `exp_output/ace_stress/`. They are 51-58 s, and the test lyric is "Умка смотрит на экран / ярко светятся огни / тихо телефон звонит / на двери висит замок / старый замок на горе / утром музей проснётся".

1. **The guides, to hear the manipulation:**
   - `guides/ru_right.flac`: accents correct;
   - `guides/ru_wrong.flac`: every word mis-accented.
2. **Cover, right guide, plain vs acute text, same seed:**
   - `audio/cover/cover_ru_right_plain_s5_00001.flac` vs `cover_ru_right_acute_s5_00001.flac` (recall 0.22 vs 0.78);
   - also s1 (0.17 vs 0.61) and s12 (0.39 vs 0.78).
3. **Cover, wrong guide:**
   - `audio/cover/cover_ru_wrong_plain_s3_00001.flac` (recall 0.11): how ACE degrades on a mis-accented guide;
   - vs `cover_ru_right_plain_s3_00001.flac`.
4. **Text2music, same seed, plain vs acute vs lengthen vs latin_acute:**
   - `audio/text/ru_plain_s7_00001.flac`, `ru_acute_s7_00001.flac`, `ru_lengthen_s7_00001.flac`, `ru_latin_acute_s7_00001.flac`;
   - listen for замо́к/за́мок, звони́т, огни́ and the intelligibility cost of lengthen and latin.
5. **Optional:** `audio/text/ru_hyphen_s1_00001.flac` and `ru_plus_s1_00001.flac`, the marks that hurt.

## Files

- **Scripts** (`scripts/`):

  | Script | Job |
  |---|---|
  | `tokenize_variants.py` | how the tokenizer splits each mark |
  | `variants.py` | the text-mark variants |
  | `gen_text.py` | text2music takes |
  | `make_cover_guides.py` | the right and wrong guides |
  | `gen_cover.py` | cover takes |
  | `probe.py` | the stress probe |
  | `validate_probe.py` | probe validation |
  | `probe_all.py` | runs the probe on every take |
  | `asr_words.py` | word-timed ASR |
  | `crosscheck.py` | verified words and lyric recall |
  | `analyze.py` | the result tables |
  | `cover_adherence.py` | does a cover take follow its guide |
  | `cover_timing.py` | diagnostic |
  | `conf_calibration.py` | diagnostic: MMS confidence is not a usable filter on cover takes |
  | `asr_peek.py` | diagnostic: Whisper on whole songs hallucinates |

  `scripts/workflows/` holds every API workflow.
- **Data:**
  - `lyrics/`, `guides/`, including the build folders, `*_score.json` and the CHiAKi stems;
  - `symbolic_head/`: the HEAD snapshot plus the generated drafts in `data/stress_guides/`.
- **Logs:**
  - `logs/gen_text.jsonl`, `gen_cover.jsonl`: one record per take, with the lyrics;
  - `logs/asr_words.jsonl`;
  - `logs/*.out`.
- **AAS JSON:** `aas/`.
- **Results:** `results/probe/*.json` (per take), `results/tables_verified.md`, `tables_conf.md`, `tables_*.json`, `verified.json`, `recall.json`, `probe_validation.json`, `cover_adherence.json`, `cover_timing.json`, `conf_calibration.json`.
- **Audio** (git-ignored): `audio/text/` (140 takes), `audio/cover/` (78 takes), `audio/cache/` (separations).
- **Converter:** `scripts/music_spec/ace_lyrics.py` with `tests/music_spec/test_ace_lyrics.py` (30 tests). It was reviewed independently: `review/review-ace-lyrics.md`, repro tests in `review/`.
  - **Fixed after review:** an empty `only` set marked everything, a string `only` was accepted, `_key` didn't strip U+0301, hyphens stayed in regex-missed tokens, input wasn't NFC-normalised, and lengthen lower-cased the doubled vowel.
  - **Documented:** in English the acute composes into a precomposed letter.
  - **Left as inherited from the reference cleaner:** a dash at the end of a line stays `—`.
