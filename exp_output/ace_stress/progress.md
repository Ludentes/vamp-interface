# ACE stress control: progress

## 2026-12-20 code + sources read
- Lyric path (ComfyUI `comfy/text_encoders/ace15.py:262,268,346-349`; upstream `prompt_utils.py:27-29`,
  `conditioning_embed.py:76-79`): lyrics are wrapped `# Languages\n{lang}\n\n# Lyric\n{lyrics}`, tokenized with the
  Qwen2 BPE tokenizer and only the **token embedding table** is used (layer [0]); an 8-layer lyric encoder in the DiT
  does all the context work. No g2p, no phonemes, no normalisation beyond the tokenizer's NFC. The same lyrics also go
  to the 5 Hz LM prompt (`ace15.py:266`), which plans the melody/rhythm codes.
- Tokenizer check (`scripts/tokenize_variants.py`, `logs/tokenize_variants.json`): U+0301 survives as its own token
  (id 53839) and splits the word (`замо́к` -> ` зам|о|́|к`); `е+U+0308` is NFC-composed to `ё`; CAPS, '+', '-',
  repeated vowels all survive as different BPE pieces. So every marking reaches the model; whether it was *learned* is
  the empirical question.
- Paper 2602.00744 §2.3: training romanised 50 % of non-Roman lyrics ("phonemic representations"). Upstream docs
  (Tutorial.md "Lyric Text Writing Tips"): UPPERCASE = intensity/shouting, repeated vowels = extend (unstable).
  Upstream issue #817 (maintainer): "best workaround remains alternative spellings that phonetically approximate the
  desired pronunciation"; IPA inline disrupts flow. #356: Russian lyrics don't fit the music. Nothing on stress marks.
- Sources saved under docs/research/sources/2026-12-21-ace-stress/ (GitHub API search with old org name failed 422,
  logged; repo moved to ACE-Music/ACE-Step-1.5).
- Coordinator: no "Sentinel"/"Player"; use everyday words (музей, экран, огни, проснётся, звонит, замок/замок, Умка;
  EN record, museum, present).

## 2026-12-20 text-path takes + guides
- Test lyric `lyrics/stress_test.{ru,en}.txt` (6 lines, our '+'/'-' format). Variants in `scripts/variants.py`
  (RU 9: plain, plain_e, acute, caps, plus, lengthen, hyphen, respell, latin_acute; EN 6: plain, acute, caps, plus,
  lengthen, hyphen). `scripts/gen_text.py` on own ComfyUI :8202 (turbo AIO, shard settings, 58 s = duration rule,
  AAS node). 75 takes in `audio/text/` (seeds 1-5). Two KSampler OOMs from other GPU jobs -> retry loop added.
- Probe `scripts/probe.py`: separation (music_eval.audio, own cache) -> MMS_FA forced alignment of the known text ->
  syllable nucleus onsets -> IOI duration / loudness / crepe pitch per syllable.
- Melody-path guides `scripts/make_cover_guides.py`: right vs wrong accent placement (long + high note), CHiAKi via a
  HEAD snapshot of the symbolic build (`symbolic_head/`, perform stage skipped, flat 65 bpm), steady accompaniment.
  `guides/{ru,en}_{right,wrong}.flac`, 51.4 s each. Side note: CHiAKi's own RU g2p mis-stresses замо́к, двери́, ви́сит,
  горе́ (the build's '+' overrides fix them).

## 2026-12-20 probe validation + first results
- Probe validation (`scripts/validate_probe.py`, `results/probe_validation.json`): on the CHiAKi guides (known
  timing) MMS onsets are within 10-20 ms (median), 97-100 % within 100 ms, and the duration/combo prominence finds
  the long note in 14/14-16/16 words, also through the separator with accompaniment. Umka v2 CHiAKi stems: 6/6 RU, 2/3 EN.
- A second CTC aligner (GigaAM raw head / wav2vec2-EN) failed validation on the guides (GigaAM drift up to 9 s,
  w2v-EN long vowels ~0.7 s late) -> disabled. Instead `scripts/asr_words.py` (GigaAM RU / Whisper EN word times on
  vocal chunks) + `scripts/crosscheck.py`: text takes, ASR-matched words agree with MMS within 0.35 s in 84 %;
  "verified" words (ASR heard the word within 0.35 s of the MMS onset) are the measurement set.
- Round 1 (verified, RU inner words): plain 0.46, acute 0.59, caps 0.58, lengthen 0.67 (n=21), respell 0.52,
  plus 0.39, hyphen 0.25, latin_acute 0.82 [0.79, 0.87] but only 31/90 words recognisable. EN: ACE garbles this EN
  lyric heavily (verified 1-4 words per variant), Whisper timing too loose to verify -> EN inconclusive.
- Melody path: ACE cover keeps the guide's timing and pitch (pitch within 50 c 0.4-0.88 where both voiced; ASR word
  times match the guide) but sings few recognisable words; wrong-accent guide -> less singing (RU voiced recall
  0.32-0.44 vs 0.42-0.76 right) and half the recognisable words (11 vs 22 of 108).
- Round 2 started: +10 seeds (6-15) for plain, acute, caps, lengthen, latin_acute and new latin_plain (1-15).

## Milestone: final (2026-12-20)
- Cover round 2 done: right+acute and right+plain to 12 seeds, right+hyphen, wrong+acute, EN acute right/wrong; probed, ASR'd, crosschecked.
- Result: right guide + acute text = recall 0.57 vs 0.36 plain (12 seeds), stress correct 0.73 vs 0.51. Text marks alone in text2music: acute neutral, lengthen 0.70 stress at a recall cost.
- Converter scripts/music_spec/ace_lyrics.py + tests (30 pass); independent review in review/, findings 1, 3-5, 7 fixed, 2 documented.
- report.md written. ComfyUI ace-stress-comfy stopped.
