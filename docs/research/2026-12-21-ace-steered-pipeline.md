---
status: live
topic: music-generation
supersedes: 2026-12-20-final-songs-build-decisions
---

# ACE-steered pipeline: direction change and the spikes behind it (2026-12-20/21)

After listening to the symbolic-route finals, Kirill turned the pipeline around. ACE-Step 1.5 is again the
final generator: "the end model to remain ACE. It generates the result. Not Piano transformer and CHiAKi.
Yet it is somehow semi controlled by pipeline results." Our score pipeline now steers ACE instead of
performing the song. This doc records the verdicts that drove the change and the results of the spikes run
for it. Each spike has its own archive with a full report; numbers here are copied from them.

## Kirill's verdicts (the requirements)

- Symbolic route, Russian: "very hard to understand"; the voice too high; "too much echo, reverb and
  metallic in the voice". The same applies to English.
- ACE English reference (best of 16, 120 s): "pretty good" except "large pauses and silences"; the silence
  at 1:15–1:30 "definitely wrong".
- ACE 72 s English take: "First 40 seconds of very little is still weak."
- ACE 66 s Russian take (seed 105): "still a bit much on reverb closer to the end but all in all good",
  although it drops the line «Тихо за роялем…».
- No named people in the songs for now: "Our quality is not good enough yet to mention specific people."
- The text is "the weakest link": rewrite from scratch about Umka, with less technical vocabulary (no
  component names).
- Measurement first, then spikes.

## Decisions

- **ACE-Step 1.5 makes the final audio.** Our pipeline supplies lyrics, duration, style tags, and in cover
  mode a melody guide rendered from our score. CHiAKi or another DiffSinger voice and Pianist Transformer are
  used only to render that guide.
- **Every take is judged by one validated harness** (`scripts/music_eval/`), before any pick.
- **New lyrics** (v3 and v3b), both carried to final songs at Kirill's request ("Let's do both").
- **Lyric text into ACE** goes through `scripts/music_spec/ace_lyrics.py`: acute accents for Russian in
  cover mode, plain text otherwise.

## Results by spike

### Pauses come from the fixed length (`exp_output/ace_pauses/report.md`)

- The reference was rendered at 120 s for 8 sung lines (about 58 s of singing); ACE fills the rest with
  instrumental. With the same lyrics at 120 s, 0 of 16 renders pass the gap gate.
- Duration rule `duration_rule()` / `--seconds auto` in `exp_output/ace_aas/scripts/run_generation.py`:
  lines × 2 bars × 4 beats × 60/bpm + intro + outro. It gave 72 s, the best gate pass rate in both
  languages; 60–66 s drops lines, 80 s and above brings back long intros. Kirill preferred a 66 s Russian take.
- The best English take beats the reference on every number (AAS 0.183 vs 0.152, recall 0.90 vs 0.80,
  longest vocal gap 1.7 s vs 25.7 s).
- Follow-up on the weak start and late reverb: a "dry close vocal" caption gives the driest Russian take with
  no late build-up; an energetic solo-piano caption gives English the fullest start. Chorus-first, intro tags
  and post-mix levelling did not help; drums improved Russian lyric coverage but change the style.

### Cover mode steers ACE's melody (`exp_output/ace_cover/report.md`)

- Our node `comfyui/custom_nodes/ace_cover_control/` takes the guide as the melody source, a separate voice
  reference, and an upstream-style cover strength (the guide for the first int(N·s) steps).
- Smoke takes follow the score on 0.60–0.75 of voiced frames (within 50 cents), against 0.03–0.06 for plain
  ACE. A synth "ah" guide fails for Russian; guides need real sung words.
- Found and fixed: ComfyUI decodes FSQ indices in bf16, which corrupts the codes (a regression test covers it).
- Guides with a one-bar intro and steady accompaniment fix the weak start.

### Synthetic-voice diction (`exp_output/music_symbolic/ru_diction/report.md`)

- New build defaults: vocal median near E4, short plate reverb instead of Freeverb, vocal 8 LU over the
  piano, CHiAKi tension −20. Russian master CER (GigaAM) 0.35 → 0.23 (ru_s5) and 0.31 → 0.14 (ru_S3).
- The metallic sound is in CHiAKi's raw render (harmonic-to-noise above 4 kHz 18 dB against about 1.5 dB for
  natural singing); lower keys and less tension reduce it.
- Awata Weak v3 (licence allows commercial use) is the clearest voice (ru_s5 CER 0.16, en_s5 0.11) and is the
  guide voice from now on.
- A code review found the new click-check exception unbounded; fixed, and three of six v2 masters now fail
  on clicks. These songs are guides now, so the clicks are not chased.

### Measurement harness (`exp_output/music_eval/report.md`)

- One CLI scores a song on intelligibility (Whisper EN, GigaAM RU), completeness, melody match (`dtw_kappa`),
  gaps and dead air, start, reverb including late build-up, ringing, buzz, clicks, register and aesthetics.
- Every metric was validated on controlled degradations; recall agrees with the earlier Whisper study at
  ρ 0.90. Gates are tiered: validated, provisional, and content (missing or repeated lines).
- Limits: Kirill's two rated packs (n = 8 each) are too small to validate anything; the start gate rests on
  one file; SongEval and audiobox-aesthetics disagree with his ratings and are reported, not gated. Seed
  spread (recall sd 0.08–0.20) is the noise floor for comparing settings.

### Word stress in ACE (`exp_output/ace_stress/report.md`)

- ACE has no stress input: lyrics reach it only as Qwen BPE tokens, with no g2p. In text-to-music the LM
  plans stress; in cover mode the guide does.
- Text marks in text-to-music: acute neutral (0.56 stress-correct vs 0.53 plain); doubled vowel 0.70 but
  intelligibility drops; '+', hyphens, capitals and romanisation hurt.
- Cover mode with a correctly accented guide plus acute: 0.73 stress-correct and recall 0.57 (plain 0.51 and
  0.36). A wrongly accented guide makes ACE mumble. Cover strength 0.5 destroys the words.
- English was inconclusive: ACE garbled the test lyric.

### Lyrics v3 (`exp_output/lyrics_v3/report.md`)

- Written from scratch from the public Umka site (`docs/research/sources/2026-12-21-lyrics-craft/`), with
  no people and no component names.
- Main: "Umka keeps the light for you" / «Умка светит для тебя»; alternative: "Umka, I'm here" /
  «Умка, я здесь». Verse, chorus, verse, chorus, bridge, chorus; the same syllable count per line in both
  languages. Meter, dictionary-stress checks and blind EN and RU reviews done.

## Next

Final songs on both lyric versions, in English and Russian: staged composer melodies, Awata guides, plain-ACE
and cover takes, harness picks, and a blind listening pack (archive `exp_output/final_v3/`).
