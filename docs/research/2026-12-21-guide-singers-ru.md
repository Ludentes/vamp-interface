---
status: live
topic: music-generation
---

# Russian guides sung by Oktyabrina and CHiAKi: variance models, pitch models, guide gates

Archive: `exp_output/guide_singers_ru/` (report.md, progress.md, scripts, probes, results; audio git-ignored).
Follows `2026-12-21-guide-voice-humanising.md` (voicebank table) and `2026-12-21-guide-pitch-ru-vowel-fix.md`.
Guide work on CPU; ACE takes in `exp_output/guide_singers_ru/ace/` (see *ACE takes*).

## Licensing

Oktyabrina_DS v1.1: commercial use needs the author's permission; porting into another vocal engine or voice cloning
(RVC and the like) is prohibited. Private test only; ask the author before any public or commercial use, including as
a guide that ACE re-sings. The ACE takes and listening MP3s below fall under the same rule: private, not for
publication. CHiAKi v1.8.1: commercial-clear, terms explicitly allow use as a guide vocal and conversion.

## The headless renderer already runs variance models

OpenUtau's `DiffSingerRenderer` runs the voicebank's variance model on every render when the acoustic model was
trained with tension, breathiness, voicing or energy inputs, and feeds the predicted curves plus the user's
TENC / BREC / VOIC / ENE curve as an offset (TENC +v/20 clamped to ±10; BREC +v·12/100 dB; VOIC +(v−100)·12/100 dB).
Our harness renders through that path and its `curves` edits key already writes those curves, so:

- no new edits key, no `Program.cs` change, shared harness DLL untouched;
- the variance model has always run for CHiAKi (the old default `tenc -20` was an offset on its prediction);
- there is no "variance off": the acoustic model needs the inputs.

The backlog item "CHiAKi variance curves in the headless renderer … needs Program.cs" is therefore already done for
constant offsets. Per-phrase random offsets can be written into the USTX by a Python step (as `add_vibrato.py` does)
and also need no harness change.

## Phonemizer and vowel typing

Both banks run through the production `DiffSingerRussianPhonemizer` with their own `dsdur/dsdict-ru.yaml`;
Oktyabrina's RU symbols and replacements are the same as Awata's. `probes/vowel_types.py` compares every `ru/*`
symbol across the duration, pitch and variance dictionaries: no mismatch for either bank (Awata's `ru/x`, `ru/y` bug
does not recur), so `pitch_vowels` is not needed. CHiAKi's pitch model has `use_note_rest: false`. Both builds:
0 placement mismatches, 0 phoneme errors, the same 3 stress overrides as Awata.

## pexp choice

Highest pexp with ≥ 95 % of notes within 15 cents: 60 for both. Oktyabrina 60 / 80 / 100: 0.976 / 0.935 / 0.865.
CHiAKi 60 / 100: 1.000 / 0.888. CHiAKi's model moves most at pexp 60 (15.4 c in-note, 17 % vibrato).

## Guide gates (v3b_ru_c1f)

A = pexp 60 + vibrato (same `add_vibrato.py`, seed 0, as the Awata arm). B = the same USTX re-rendered with constant
offsets: Oktyabrina tension −20, voicing 85; CHiAKi tension −20, breathiness +25.

| guide | in-note c | held w/ vibrato | within 15 c (all / vowel) | GigaAM recall | Whisper recall | kappa | ring dB | buzz dB | clicks | failed checks |
|---|---|---|---|---|---|---|---|---|---|---|
| base (Awata, flat) | 2.9 | 0 % | 1.000 / 1.000 | 0.892 | 0.775 | 0.764 | 9.7 | 5.3 | 17 | clicks |
| Awata pexp60fixvib (adopted) | 11.5 | 39 % | 0.947 / 0.976 | 0.833 | 0.784 | 0.701 | 7.7 | 4.9 | 8 | clicks |
| Oktyabrina A | 11.6 | 44 % | 0.965 / 0.988 | 0.882 | 0.696 | 0.754 | 7.4 | 7.4 | 0 | none |
| Oktyabrina B | 12.0 | 46 % | 0.959 / 0.976 | **0.931** | **0.951** | 0.755 | 8.9 | 6.4 | 2 | none |
| CHiAKi A | 15.0 | 36 % | 0.994 / 0.994 | 0.843 | 0.520 | 0.648 | 8.8 | 10.3 | 0 | skipped line, buzz |
| CHiAKi B | 19.5 | 32 % | 1.000 / 0.994 | 0.843 | 0.618 | 0.634 | 9.9 | 8.2 | 4 | skipped line, buzz, clicks |

Harness v1.4 on CPU; base and Awata re-scored on CPU match the earlier GPU recall exactly. CHiAKi drops line 21
("умка я здесь", last chorus) in both arms. CHiAKi B's higher in-note figure with the same pitch line is pYIN reading
the breathier render, not sung pitch.

## Verdict

- Oktyabrina B is the first RU guide to pass every gate and every harness check, with the best words so far
  (GigaAM 0.931, Whisper 0.951) and kappa above the adopted Awata guide. ACE takes: Oktyabrina B first, Oktyabrina A
  as its control.
- CHiAKi, the commercial-clear option, keeps notes best but loses words and is buzzy; not worth ACE takes as is.
  **Superseded, 2026-12-23:** with K=3 its covers keep the words (`2026-12-23-chiaki-guide-retest.md`).
- Awata pexp60fixvib stays the RU guide until the Oktyabrina author answers.
  **Correction, 2026-12-23:** this line called Awata "commercial-safe". It is not: its bundled vocoder is CC BY-NC-SA 4.0 and
  three of its training sets are non-commercial. See `docs/research/2026-12-23-rights-check-pipeline-output.md`.
- Listening clips (first verse, blind letters): `exp_output/guide_singers_ru/listen/guide_a..e.mp3`, key in
  `results/listen_key.md`. A vs B within a singer is one render each, with fresh sampler noise.

## ACE takes

Archive `exp_output/guide_singers_ru/ace/` (report.md, progress.md, scripts, probes, results). v3b_ru_c1f, cs 1.0,
capA_dry, acute lyrics, K=2 and K=3, seeds 1-4, harness v1.4. Awata pexp60fixvib takes reused from guide_pitch_ru (K=2)
and spike_no_voice A0K3 (K=3) after a workflow-equality check. Medians:

| arm | note hits | kappa | GigaAM recall | skipped s1-s4 | ring dB | in-note c / vib | Awata dist | own-guide dist | gate |
|---|---|---|---|---|---|---|---|---|---|
| Awata K=2 (production) | 0.938 | 0.702 | 0.853 | 5,1,1,0 | 10.6 | 9.6 / 0.34 | 29.6 | 29.6 | 4/4 |
| Awata K=3 | 0.984 | 0.794 | 0.917 | 1,1,1,1 | 11.3 | 11.9 / 0.36 | 30.4 | 30.4 | 4/4 |
| Oktyabrina B K=2 | 0.897 | 0.597 | 0.774 | 4,4,4,4 | 10.4 | 11.4 / 0.40 | 31.1 | 29.5 | 1/4 |
| Oktyabrina B K=3 | **0.997** | **0.841** | 0.809 | 5,1,3,4 | 10.9 | 10.9 / 0.46 | 29.7 | 23.4 | 3/4 |
| Oktyabrina A K=2 | 0.798 | 0.514 | 0.819 | 4,2,1,2 | 9.8 | 10.9 / 0.41 | 29.9 | 29.1 | 0/4 |
| Oktyabrina A K=3 | 0.984 | 0.800 | **0.927** | **2,0,1,0** | **9.8** | 11.4 / 0.45 | 28.9 | 25.9 | 4/4 |

- K=3 beats K=2 for all three guides on hits, recall, kappa and skipped lines; the spike's K=3 finding holds across
  singers.
- Oktyabrina A at K=3 is the best RU cell by the measures (recall, skipped lines, ringing; hits equal to Awata K=3).
- Oktyabrina B, the better guide by its own gates, loses the bridge (lines 16-19) in 7 of 8 ACE takes though the guide
  sings it cleanly; ACE's vocal falls in level there. Guide gates do not predict this. Its notes are the best of any cell.
- ACE's vocal sits closer to the Oktyabrina guide voice (23-26) than Awata covers sit to Awata (30); distance to
  Awata is about equal in every arm.
- Blind set Oktyabrina B K=3 vs Awata K=3, 8 trials, excerpts 3-43 s / 54-94 s (they do not reach the bridge):
  `exp_output/music_symbolic/finals/mp3_guide_singers_ru/` with `answers.md`; key in `ace/results/listen_key.md`.
  Next set if the measures are to be tested by ear: Oktyabrina A K=3 vs Awata K=3, plus a bridge excerpt.
