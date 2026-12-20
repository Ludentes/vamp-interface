# Voicebank survey: lower voices that sing Russian (and English) in OpenUtau

Date: 2026-12-20. Author: survey subagent. Status: research only, nothing installed into OpenUtau.
Sources saved under `docs/research/sources/2026-12-21-ru-diction/` (raw + text + card + `fetch-log.jsonl`).

## Question

The current voice, CHiAKi v1.8.1 (multilingual DiffSinger, high female), sounds metallic and devoices
Russian voiced consonants. The songs will move about an octave down (median around A3 to E4). Which open
OpenUtau voicebanks sing Russian natively (trained on Russian data, not phoneme-composed), also sing
English, sit lower (male, alto, mezzo), and let us release songs commercially?

## Short answer

- **Licence catch found after download:** Daisuke and Oktyabrina render through tigermeat's `tgm_hifigan`
  vocoder, whose bundled licence is CC-BY-NC 4.0 with no carve-out for rendered audio. Awata Weak uses the
  OpenVPI community vocoder, whose page explicitly allows commercial work made with it.

- The best source for Russian-native DiffSinger voices is the Russian community catalogue **ViSingers**
  (`github.com/ViSingers/singers-data`, `data.json`, 28 singers). It lists four Russian-made multilingual
  DiffSinger banks: **Daisuke** (male), **Oktyabrina**, **Awata Weak** and **Majo** (female).
  Daisuke and Oktyabrina come from the same makers (CHR0MA/XHR0ME, plus D_13 for Oktyabrina).
- The only **male, Russian-native, English-capable** DiffSinger bank found with a public download is
  **Daisuke** (Russian, Japanese and English in the dataset; seven vocal modes including *Mature*, "deep and
  masculine"). Its terms say commercial use of the voicebank is allowed, but the same list also says
  "Commercial Use: Need a permission" and that political content needs permission. Ask the author before
  a commercial release.
- English-native lower voices with a clean free commercial licence were **not found**. The good English male
  DiffSinger banks (TIGER A2–C#5, Canary baritone, Laru Mine A2–C4, Apollo baritone A2–F4) are either paid
  licence, "with permission", or have no published terms. Russian is only cross-lingual (XLS) in all of them.
- **CHiAKi itself** remains the cleanest licence: free commercial use, credit required, and voice conversion
  (RVC or similar) of its output is explicitly allowed with a "Guide Vocal: CHiAKi (DiffSinger)" credit. That
  makes "render with CHiAKi, then convert to a lower timbre" a licence-clean fallback, provided the target
  timbre is itself licensed.
- **SoulX-Singer** (Soul AI Lab, Apache-2.0 code and weights) is score-driven (lyrics + MIDI notes, or F0)
  and zero-shot from a reference voice, but it is trained on Mandarin, English and Cantonese only. It is
  practical for English, not for Russian. Weights: 2.8 GB SVS + 2.8 GB SVC, plus 6.9 GB preprocessing models.
- No open score-driven **Russian** singing system outside OpenUtau/DiffSinger was found (no Russian singing
  corpus or model surfaced; NNSVS/VISinger have no Russian release).

## Downloads (evaluation copies, not installed)

All under `/home/newub/w/openutau/singers-candidates/` (outside the repo; not unzipped; nothing put in the
OpenUtau Singers folder). Checksums also in `/home/newub/w/openutau/singers-candidates/SHA256SUMS`.

| Path | Size | SHA256 |
|---|---|---|
| `daisuke/Daisuke_DS_v114.1.wavenet.zip` | 735,726,762 B | `1f69c39ab40904beb1f5f72887894ba70337f1b5669650ba114e937c63105288` |
| `oktyabrina/Oktyabrina_DS_v1.1.zip` | 729,035,353 B | `b3d268b70cd12e60663a2bea8e447ce3ce0873c25157836e5068897dd23bdeea` |
| `awata_weak/Awata_Weak_DS_v3.zip` | 461,684,451 B | `cbfff37dae3cc69abee76ec6c6285d8ac0a14b0da92027486091bd3034e3567e` |
| `awata_weak/diffs_ru_hhskt_v1.0.2.dll` (Russian phonemizer for Awata, MIT) | 5,394,944 B | `d4a06301ef3e19e94eb1e3b394027d2fcc932fc0d4f91827d356c8d50db1a622` |

Daisuke was downloaded for **evaluation only**: its own terms require permission for commercial use (see
its card). Oktyabrina and Awata Weak state commercial use is allowed.

### What the bank configs show (read from the zips with `unzip -p`, not extracted)

- **Daisuke** and **Oktyabrina** (same build pipeline): default phonemizer is the stock
  `OpenUtau.Plugin.Builtin.DiffSingerPhonemizer`; both ship `dsdict-ru.yaml` **and** `dsdict-ru-hhskt.yaml`, so
  either the stock OpenUtau DiffSinger Russian phonemizer or the hhskt one works. Acoustic model: 44.1 kHz,
  128 mel bins, hop 512; `use_lang_id`, **voicing and tension embeds** (no breathiness, no energy, no key-shift
  embed); separate duration, pitch and variance models (`dsdur`, `dspitch`, `dsvariance`). Language ids:
  en, fr, ja, ko, pt, ru, zh. Daisuke modes: classic, standard, warm, vivid, powerful, falsetto, mature.
  Oktyabrina modes: Normal, Open, Whisper, Falsetto.
  **Vocoder: `pc_tgm_hifigan_100` (tigermeat), licence file says CC-BY-NC 4.0.** That licence text does not
  say whether rendered audio is covered (unlike the OpenVPI vocoder page, below). Treat as a release risk;
  the mel settings match the OpenVPI community vocoder (44.1 kHz, 128 bins, hop 512, fmin 40, fmax 16000),
  so swapping `dsconfig.yaml`'s `vocoder:` to the OpenVPI `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` is
  technically possible; for Daisuke that edit may clash with its "no reverse engineering / porting" terms, so
  ask the author at the same time as asking about commercial use.
- **Awata Weak v3**: default phonemizer `OpenUtau.Core.DiffSinger.DiffSingerPhonemizer`; ships `dsdict-ru.yaml`
  and `dsdict-ru-hhskt.yaml` (author says use the hhskt phonemizer for Russian). Acoustic: 44.1 kHz, 128 bins;
  **key-shift embed on** (so OpenUtau tone shift/gender is a trained control, useful for lowering), no
  voicing/tension/breathiness embeds. Modes: original, soft, soft_old, vivid, mature, dark, cute. Language ids:
  en, ja, ko, pt, ru, zh. **Vocoder: OpenVPI community `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`**, weights
  CC BY-NC-SA 4.0, but OpenVPI states "Synthesizing or producing commercial work with this vocoder is not
  constrained by the license" (https://openvpi.github.io/vocoders/).

## Ranked recommendations

### Russian diction (native Russian data)

1. **Daisuke** — Russian native, dataset includes Russian; male. Phonemizer: the stock OpenUtau DiffSinger
   Russian phonemizer is presumably used (bank lists `ru` among its languages; confirm from the bank's
   `dsdict` after unzip).
2. **Awata Weak DS v3** — the author also made a Russian CVC UTAU bank and a Russian Vocaloid4 freeloid, so
   Russian recordings exist; DiffSinger Russian requires a dedicated G2P phonemizer
   (`Megageorgio/hhskt_ru_phonemizer`, MIT), which suggests its own Russian phone set rather than borrowed
   phonemes.
3. **Oktyabrina** — Russian makers, `ru` listed first among languages; whether Russian is in its training
   data is not stated on the page.

(Majo also says "Native language: Russian" but needs the 860 MB `#S_00-CORE` and publishes no terms.)

### Lower tessitura (target median A3–E4)

1. **Daisuke** (male; *Mature* and *Powerful* modes; *Standard* is chest-only). No numeric range published.
2. **Apollo DS 1.0** (baritone, A2–F4) — but Russian is cross-lingual only and terms are not published.
3. **Awata Weak** *Mature* / *Dark* modes, or **CHiAKi** with the gender curve and tone shift (CHiAKi
   recommended range C3–G5, usable down to G#2; tone shift should stay above −7 semitones).

### Licence permits commercial song release

1. **CHiAKi** — free commercial, credit required, voice conversion allowed.
2. **Awata Weak** — "Commercial Use of Voicebank Allowed: Yes"; no other terms published (so no explicit
   statement on voice conversion; the author also ships an RVC model of the same voice). Its vocoder is the
   OpenVPI community one, whose page explicitly frees commercial output.
3. **Oktyabrina** — "Commercial Use of Voicebank Allowed: Yes"; no other terms published. **But** it ships
   tigermeat's `tgm_hifigan` vocoder under CC-BY-NC 4.0, which leaves rendered-audio commerciality unclear.
   (**Daisuke** would rank here but its terms contradict themselves and forbid porting/RVC; see its card.)

### English (peer ranking)

1. **Daisuke** — English is in the recorded dataset; male; the only one that is plausibly good at both.
2. **CHiAKi** — page says strongest in Japanese, English and Chinese; commercial-clean; but high female.
3. **TIGER** (male, A2–C#5, English primary) — best-documented English male DiffSinger bank, but commercial
   use requires buying a licence; derivatives forbidden. Canary (baritone, English primary) needs
   permission from JAE VOCAL PROJECT.

## Candidate cards

Licence field legend: "commercial" means commercial release of songs rendered with the bank.

### Daisuke (DiffSinger v114.1, wavenet)
- Author: CHR0MA / XHR0ME (Russian). Repo: https://github.com/XHR0ME/daisukeds (3 stars, last push 2026-05-11).
- Voice: male, "bright"; seven modes: Standard (chest only), Classic (calm, falsetto highs), Warm, Vivid,
  Powerful (strong, masculine), Falsetto, Mature ("deep and masculine strong voice"). No numeric range given.
- Languages: native Russian; dataset includes Russian, Japanese, English; also fr, ko, pt, zh (cross-lingual).
- Engine: trained with a "DiffSinger Mix-LN fork" (release note); file name says wavenet backbone.
  Variance/curve support and phonemizer to confirm from the bank's yaml after unzip.
- Licence (README, EN and RU): "Commercial Use of Voicebank Allowed: Yes" **but** also
  "Commercial Use: Need a permission" (RU README line 59: "Коммерческое использование: Требуется разрешение").
  Credit the bank by its exact name. Political content needs permission; religious content that offends,
  "fake information" and discrediting the voicer are prohibited. Porting into other engines and voice
  cloning (RVC) are prohibited; model extraction prohibited. Redistribution of the bank prohibited; rendered
  vocals may be shared freely.
- Download: https://github.com/XHR0ME/daisukeds/releases/download/diffsinger_v_114.1/Daisuke_DS_v114.1.wavenet.zip (735.7 MB).
- Verdict: best fit for "male, Russian-native, also English". **Needs written permission before a commercial
  release** (email/Telegram of the author; YouTube @chr0ma313, t.me/xhr0m1). Song topics must not be political
  without permission.

### Oktyabrina (DiffSinger v1.1)
- Authors: D_13, CHR0MA/XHR0ME. Repo: https://github.com/chara964max/Oktyabrina (last push 2026-04-11).
- Voice: female android; modes per samples: Normal, Open, Falsetto, Whisper. No range given.
- Languages: ru, jp, en, ko, zh, pt, fr (Russian listed first; makers are Russian; training data not stated).
- Licence: "Commercial Use of Voicebank Allowed: Yes", character too, R-18 allowed. Nothing else published
  (no credit rule, nothing on voice conversion).
- Download: https://github.com/chara964max/Oktyabrina/releases/download/Diffsinger/Oktyabrina_DS_v1.1.zip (729 MB).

### Awata Weak (DiffSinger v3.0)
- Author: HHS_kt (hhskt, Russian; VK hhs_kt). Repo: https://github.com/hhskt/Awata_Weak (7 stars; DS v3 released
  2025-09-28, repo pushed 2026-09-26). Member of ViSingers Creators.
- Voice: female, "soft and feminine", young; modes per samples: Original, Soft, Vivid, **Mature**, **Dark**, Cute.
- Languages: Russian, English, Japanese, Portuguese, Korean, Chinese. Russian needs the external
  `diffs_ru_hhskt` phonemizer (custom Russian G2P; MIT; https://github.com/Megageorgio/hhskt_ru_phonemizer,
  v1.0.2, 5.4 MB DLL). The author also has a Russian CVC UTAU bank and a Russian Vocaloid4 freeloid, so Russian
  recordings of this voice exist.
- Licence: "Commercial Use of Voicebank Allowed: Yes", character too. Nothing else published.
- Download: https://github.com/hhskt/Awata_Weak/releases/download/diffsinger_v3.0/Awata_Weak_DS_v3.zip (461.7 MB).
- Note: a young soft voice; even in Mature/Dark it is unlikely to be a true alto. Worth one A/B for diction.

### Majo (#SOUND, DiffSinger v100)
- Author: #SOUND team (XHR0ME). Repo: https://github.com/XHR0ME/Majo (released 2026-12-15).
- Voice: female, "vivid"; modes Standard, Dynamic, Vivid, Languid, Mellow. Native language Russian.
- Needs `#S_00-CORE` (https://github.com/XHR0ME/-S_00-CORE, 859.6 MB) plus the 10.1 MB Majo pack.
- Licence: "By downloading this, you automatically agree to all of the following terms" — but no terms listed.
  Not downloaded.

### CHiAKi (current voice, for comparison)
- https://huggingface.co/chiakic/chiaki-diffsinger ; OpenUtau build https://github.com/chiakich/OpenUtau-chiaki.
- Range: recommended C3–G5, usable G#2–B2; tone shift should stay above −7 semitones; gender curve
  +42..+100 gives a boyish to deeper voice.
- Russian is among 13 natively trained languages (page claim); strongest in Japanese, English, Chinese.
- Licence: free commercial use, credit required ("Vocal: CHiAKi (DiffSinger)"); **voice conversion of the output
  is allowed** (credit "Guide Vocal: CHiAKi (DiffSinger)"); no model extraction, no reselling the bank.

### English male banks (Russian only cross-lingual)
- **TIGER** (tigermeat): male, A2–C#5; English/Japanese/Mandarin primary; Russian XLS; pitch model and
  custom vocoder; Gender/Velocity curves. Commercial use **by purchase of licence**; derivatives forbidden.
  Download from tigermeat.xyz. https://diffsinger.miraheze.org/wiki/TIGER
- **Canary** (tigermeat, JAE VOCAL PROJECT): male baritone; English/Japanese/Mandarin/Spanish primary; Russian
  XLS. Commercial use **with permission**. https://diffsinger.miraheze.org/wiki/Canary
- **Laru Mine** (Minato): masculine, A2–C4; Japanese/French/English/Spanish; no Russian; no tension/breathiness.
  Commercial **with permission**, credit required. https://diffsinger.miraheze.org/wiki/Laru_Mine
- **Apollo DS 1.0** (KAISKE): baritone, A2–F4; recorded PT-BR/JP/EN, Russian cross-lingual; Normal, Legacy,
  Soft, Whisper, Hard, **Bass** colours; extra-parameter build with tone shift, gender, voicing, breathiness,
  tension. **No terms published** on the download page. Google Drive downloads.
  https://sites.google.com/view/cabaretike/downloads/apollo-diffsinger
- **Peiton** (Nebula Meadow): tenor, Japanese/English, beta; terms "WIP".
- **Abari Renji** (catstercatster): male, DiffSinger en/es/fr/ja/th; no Russian; no terms published.

### Others checked
- **Nishiren Gard** (Gardanana): androgynous, G3–D5, 14 languages incl. Russian (accent warned outside EN/JA);
  full variance set; commercial **with permission**.
- **Miyo** (mezzo-soprano, nonbinary; Russian XLS): commercial by purchase of licence.
- **Azure Cobalt** (asteriski): feminine-to-androgynous alto; en/ja/zh/ko; no Russian; commercial "varies by
  release"; beta.
- **LUNAI Project** (keiro, Russian DiffSinger group; lunaiproject.github.io): site states "Commercial use
  requires permission" and "AI training on this voice is prohibited". Voice list is in a JS app and was not
  extracted.
- **Rusnovski / Emerald / Ilari** (UTAU fandom): Russian UTAU banks; no released DiffSinger.

## SoulX-Singer and other score-driven systems

- **SoulX-Singer** (Soul AI Lab; https://github.com/Soul-AILab/SoulX-Singer; arXiv 2602.07803). Licence
  Apache-2.0 for code and weights (model card adds "intended for research, education and legitimate
  applications"; no impersonation without consent). Training data: 42,000+ hours of Mandarin, English,
  Cantonese. **No Russian.** SVS takes lyrics + MIDI notes (or an F0 contour) plus a **prompt recording of the
  target singer** (zero-shot timbre). In the released code the SVS demo relies on metadata from its
  preprocessing pipeline (separation + transcription), which the authors say should be corrected by hand in
  their MIDI editor; "user-friendly MIDI-based input" is still on their TODO list. Weights:
  `Soul-AILab/SoulX-Singer` model.pt 2.8 GB + model-svc.pt 2.8 GB; `Soul-AILab/SoulX-Singer-Preprocess` 6.9 GB
  (separation, dereverb, Parakeet ASR, RMVPE, ROSVOT). Output 24 kHz mono (GGUF port's statement). GPU needs
  not stated. Verdict: practical for **English** with some plumbing (we already have scores, so we would write
  its metadata directly from our score instead of transcribing); **not usable for Russian SVS**. Its SVC model
  is "language-agnostic" audio-to-audio, so it could re-voice a Russian CHiAKi render into a lower timbre
  from a licensed/consenting reference voice; CHiAKi's terms permit that.
- No open score-driven **Russian** singing model outside the OpenUtau/DiffSinger ecosystem was found.
  NNSVS and VISinger have no Russian release; the Russian corpora that surfaced are speech (Balalaika,
  non-commercial; Mozilla "Dmitri" CC0 speech).

## Failed or partial fetches

- `utau.wiki/diffsinger` — 404.
- `vocalsynth.fandom.com/wiki/DiffSinger` — 402.
- `gh.r-mj.com` mirror — DNS failure.
- LUNAI Project site — JS single-page app; voice list not extractable from the static bundle.
- VK community pages — not attempted (usually not fetchable); Telegram not attempted.

## Suggested next step

Render one Russian and one English test phrase (same score, an octave down) with Daisuke (Mature, Powerful),
Oktyabrina (Normal), Awata Weak (Mature, Dark, with the hhskt phonemizer) and CHiAKi (tone shift −7 + gender
curve), then grade voiced-consonant devoicing by ear and with the existing Whisper/AAS lyric-coverage check.
If Daisuke wins, ask the author for commercial permission before release.
