# guide_singers_ru: Russian guides sung by Oktyabrina and CHiAKi

Same song, score and timing as the production RU guide (`v3b_ru_c1f`), sung by two voicebanks whose acoustic
models take expression inputs, next to the adopted Awata guide (pexp60fixvib). CPU only, `nice -n 15`; no ACE takes.

## Licensing

- **Oktyabrina_DS v1.1**: commercial use needs the author's permission (Telegram @No_D13); "porting into another
  vocal engine (SVS or voice cloning such as RVC)" is prohibited. Everything here is a private test only. A guide
  sung by her and then covered by ACE is close to the "voice cloning" line; ask the author before any public or
  commercial use, including as a guide.
- **CHiAKi v1.8.1**: commercial-clear; its terms explicitly allow using rendered vocals as a guide vocal and
  converting them (credit "Guide Vocal: CHiAKi (DiffSinger)").

## How the headless renderer handles variance models (no code change needed)

OpenUtau's `DiffSingerRenderer` (src `OpenUtau.Core/DiffSinger/DiffSingerRenderer.cs`, "Variance: Energy, Breathiness,
Voicing and Tension"): when the acoustic model was trained with any of these inputs, **every render runs the
voicebank's variance model** on the phrase (with the phrase's pitch, PITD included) and feeds the predicted curves
to the acoustic model, each plus the user's curve as an offset (`DiffSingerUtils.VarianceDeltaFunctions`):

- TENC (tension): predicted + value/20, clamped to -10..10;
- BREC (breathiness): predicted + value x 12/100 dB, clamped to -96..0;
- VOIC (voicing): predicted + (value - 100) x 12/100 dB, clamped to -96..0;
- ENE (energy): predicted + value x 12/100.

Our harness renders through that path, and its existing `curves` edits key already writes TENC/BREC/VOIC as constant
curves, so the variance model has always run for CHiAKi (the old production default `tenc -20` was such an offset).
There is no "variance off" switch: the acoustic model cannot run without the inputs. So no edits key, no Program.cs
change, and the shared harness DLL was not touched. Arm A of each singer therefore already uses the variance model's
predicted curves unchanged; arm B adds modest constant offsets.

## Phonemizer, dictionaries and the vowel-typing check

- Both singers are driven by the production `DiffSingerRussianPhonemizer` with their own `dsdur/dsdict-ru.yaml`
  (base RussianG2p symbols replaced by the bank's `ru/*` symbols). Oktyabrina's RU symbol set and replacements are
  the same as Awata's (ru/ax, ru/x, ru/ex ...); CHiAKi's are its own (ru/A, ru/E, ru/Y ...).
- `probes/vowel_types.py` (results/vowel_types.txt) compares every `ru/*` symbol's type across the duration, pitch
  and variance dictionaries: **no mismatch for Oktyabrina or CHiAKi** (Awata: ru/x stop and ru/y semivowel in the
  pitch dictionary, the known bug). So `pitch_vowels` is not needed for either. CHiAKi's pitch model also has
  `use_note_rest: false`, so it cannot mark notes as rests at all.
- Builds: 0 syllable/note mismatches, 0 vowel-count mismatches, 0 phoneme errors, 3 stress overrides applied (same
  as Awata) for both singers.
- Oktyabrina's pitch model has a single speaker (`embeds/pitch`); OpenUtau logs a harmless fallback warning for the
  voice-colour suffix. Default subbank for both (Oktyabrina "1 Normal", CHiAKi its only colour).

## Choosing pexp (pitch model only, no vibrato)

| singer | pexp | in-note c | held w/ vibrato | within 15 c (all / vowel frames) | p95 c |
|---|---|---|---|---|---|
| Oktyabrina | 60 | 8.4 | 8 % | 0.976 / 0.982 | 10.8 |
| Oktyabrina | 80 | 14.2 | 18 % | 0.935 / 0.929 | 19.2 |
| Oktyabrina | 100 | 15.2 | 15 % | 0.865 / 0.851 | 27.7 |
| CHiAKi | 60 | 15.4 | 17 % | 1.000 / 1.000 | 10.8 |
| CHiAKi | 100 | 18.3 | 44 % | 0.888 / 0.906 | 19.2 |

Rule: the highest pexp keeping >= 95 % of notes within 15 c: 60 for both. CHiAKi's pitch model moves far more than
Awata's at the same pexp (15.4 c vs 10.7 c) and keeps every note centre.

## Arms

- A = pexp 60 pitch line + `add_vibrato.py` (seed 0, as the Awata arm) re-rendered with `load_rendered_pitch` off
  (`scripts/build_rerender_arm.sh`), variance model's predicted curves as they are.
- B = the same USTX (same pitch sample, same vibrato) re-rendered with constant offsets:
  Oktyabrina `tenc -20, voic 85` (tension -1 unit, voicing -1.8 dB); CHiAKi `tenc -20, brec 25` (tension -1 unit,
  the old CHiAKi production default; breathiness +3 dB). The DiffSinger sampler draws fresh noise each render, so
  A vs B also contains render-to-render noise.

## Guide gates (v3b_ru_c1f; in-note 8-20 c, vibrato 25-45 %, >= 95 % notes within 15 c, recall >= baseline)

| arm | in-note c | held w/ vib | within 15 c all / vowel frames | p95 dev c | GigaAM recall / cer | Whisper recall | kappa | ring dB | failed harness checks |
|---|---|---|---|---|---|---|---|---|---|
| base | 2.9 | 0.00 | 1.000 / 1.000 | 9.2 | 0.892 / 0.038 | 0.775 | 0.764 | 9.7 | clicks |
| awata_pexp60fixvib | 11.5 | 0.39 | 0.947 / 0.976 | 13.5 | 0.833 / 0.048 | 0.784 | 0.701 | 7.7 | clicks |
| okt_pexp60vib | 11.6 | 0.44 | 0.965 / 0.988 | 10.8 | 0.882 / 0.034 | 0.696 | 0.754 | 7.4 | - |
| okt_pexp60vib_var | 12.0 | 0.46 | 0.959 / 0.976 | 10.8 | 0.931 / 0.017 | 0.951 | 0.755 | 8.9 | - |
| chi_pexp60vib | 15.0 | 0.36 | 0.994 / 0.994 | 10.8 | 0.843 / 0.052 | 0.520 | 0.648 | 8.8 | no_skipped_line,metallic_buzz |
| chi_pexp60vib_var | 19.5 | 0.32 | 1.000 / 0.994 | 10.8 | 0.843 / 0.061 | 0.618 | 0.634 | 9.9 | no_skipped_line,metallic_buzz,clicks |

Harness values behind the failures: metallic_buzz (rule <= 8 dB) base 5.3, Awata 4.9, Oktyabrina A 7.4 / B 6.4,
CHiAKi A 10.3 / B 8.2; clicks (rule <= 3) base 17, Awata 8, Oktyabrina A 0 / B 2, CHiAKi A 0 / B 4; skipped lines:
CHiAKi A and B both drop line 21 ("умка я здесь", final chorus). "in-note c" on CHiAKi B is 19.5 vs 15.0 on A with the
same pitch line and vibrato: the breathier render shifts pYIN's estimate, not the sung pitch (within 15 c 1.000).

The harness ran on CPU here (CUDA hidden); base and Awata re-scored on CPU give the same GigaAM recall as the earlier
GPU scoring (0.892, 0.833).

## Verdict and which arms deserve ACE takes

- **Oktyabrina B (okt_pexp60vib_var: pexp 60 + vibrato, tension -20, voicing 85)** passes every guide gate and every
  harness check, with the best words of any RU guide so far: GigaAM recall 0.931 (base 0.892, Awata 0.833), Whisper
  0.951 (base 0.775), cer 0.017; in-note 12.0 c, 46 % of held notes vibrating, 0.959 of notes within 15 c, kappa
  0.755 (Awata 0.701), ringing 8.9 dB, buzz 6.4, clicks 2. **Worth ACE takes first.**
- **Oktyabrina A (okt_pexp60vib)** passes every harness check (the first guide with no clicks failure) and the pitch
  gates (11.6 c, 44 %, 0.965); GigaAM recall 0.882 is 0.010 under the baseline, inside the ~0.07 ASR noise seen on
  near-identical renders. **Worth ACE takes as the control** for B (same pitch line; B minus A = the offsets plus
  render noise).
- **CHiAKi A and B**: best note accuracy (0.994-1.000) and the most model motion, but both skip the final-chorus
  line 21 for the ASR, recall 0.843, Whisper 0.52-0.62, kappa 0.63-0.65, and metallic buzz over the gate (10.3; the
  tension/breathiness offsets bring it to 8.2). **Not worth ACE takes as they stand.** Next for the commercial-clear
  route: a stronger tension cut only on long notes, or CHiAKi with Awata's acoustic route left out (P3 SVC), not more
  constant offsets.
- Awata pexp60fixvib (adopted) stays the commercial-safe RU guide; Oktyabrina is better on every gate but needs the
  author's permission for any non-private use.
- Listening still decides; the A/B difference within each singer is one render each (fresh sampler noise).

## Listening clips

`listen/guide_a.mp3` .. `guide_e.mp3`: first verse (0-32.8 s of the full guide, up to the breath before the first
chorus), 320 kbps, metadata stripped; order shuffled with `random.Random(20261221)`. Key: `results/listen_key.md`
(keep it from the listener).

## Reproduce

```
G=exp_output/guide_singers_ru
python3 -I $G/probes/vowel_types.py /home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/{Awata_Weak_DS_v3,Oktyabrina_DS_v1.1,Chiaki}
bash $G/scripts/run_base_arms.sh; bash $G/scripts/run_okt80.sh            # pexp arms (CPU, 6-9 min each)
bash $G/scripts/run_chi_arms.sh; bash $G/scripts/run_okt_arms.sh          # A and B arms
bash $G/scripts/guide_gates.sh chi_pexp60vib chi_pexp60vib_var            # gates (harness 10-30 min per guide on CPU)
bash $G/scripts/guide_gates.sh okt_pexp60vib okt_pexp60vib_var
python3 $G/scripts/gate_table.py $G v3b_ru_c1f base awata_pexp60fixvib okt_pexp60vib okt_pexp60vib_var chi_pexp60vib chi_pexp60vib_var
bash $G/scripts/run_listen_clips.sh
```
Voice configs: `scripts/cfg_{okt,chi}_pexp{60,80,100}.json`. ACE takes would use
`exp_output/guide_pitch_ru/scripts/sweep_takes.sh` pointed at `guides/v3b_ru_c1f_<arm>_full.json` here.
