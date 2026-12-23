---
status: live
topic: music-generation
---

# Rights check for assumption A5 (fact check, not legal advice). All sources fetched 2026-12-23.

**Bottom line: the current pipeline's songs are not clear to sell.** The guide voice is the problem, not ACE-Step.
- The Awata bundle's vocoder is OpenVPI's PC-NSF-HiFiGAN 2025.02, licensed **CC BY-NC-SA 4.0** (non-commercial).
- Awata's readme lists training datasets that include CSD, M4Singer and Tohoku Kiritan, all non-commercial.
- The voice author's "commercial use allowed" line cannot by itself lift either restriction.
- `docs/research/2026-12-21-guide-singers-ru.md` calls Awata "the commercial-safe RU guide". That is not supported.
- ACE covers start from the noised Awata guide, so the restriction plausibly follows into ACE output. This is my inference and legally untested.

Archive: `/home/newub/w/vamp-interface/docs/research/sources/2026-12-23-product-strategy/`. It is shared with other fetches. Progress file: `/home/newub/w/vamp-interface/exp_output/product_strategy/progress-rights.md`.

### Components

Roles: OUT = in the output audio; CHECK = used only to check; SHIP = sent to a playground visitor. URLs are listed below the table by key.

| Component | Role | Licence | Quoted sentence | Key | Verdict |
|---|---|---|---|---|---|
| ACE-Step 1.5 turbo (DiT, LM, VAE) | OUT (ACE takes; SHIP if "finished recording" is added) | MIT | "You can strictly use the generated music for **commercial purposes**." | U1 | Clear; training-data risk below |
| Qwen3 text encoder inside the ACE checkpoint | conditioning only | Apache 2.0 (card) | licence tag only: "license: apache-2.0" | U2 | Clear |
| Awata Weak v3 voicebank | OUT, SHIP (voice stems) | author's terms | "Commercial use of the voicebank and character is allowed without permission." | U3, L1 | **Needs permission** (datasets and vocoder) |
| Awata's vocoder (openvpi pc_nsf_hifigan 2025.02) | OUT, SHIP | CC BY-NC-SA 4.0 | "Pretrained models are released under the Attribution-NonCommercial-ShareAlike 4.0 International license." | U4 | **Needs permission** for any commercial use |
| Awata training data: CSD | behind the voice | CC BY-NC-SA 4.0 | licence field: "cc-by-nc-sa-4.0" | U5 | Risk |
| Awata training data: M4Singer | behind the voice | CC BY-NC-SA 4.0 | "We agree to the dataset license: CC BY-NC-SA 4.0 (NonCommercial!)." | U6 | Risk |
| Awata training data: Tohoku Kiritan | behind the voice | research, non-commercial | 「本件音声データを使った成果物については商用目的で利用しないこと。」 (do not use results made with this data commercially) | U7 | Risk |
| Awata training data: Brapa REO, Tigermeat, Lotte V | behind the voice | not checked | none | none | Unknown |
| CHiAKi voicebank (build.py default; the current jazz builds use Awata) | OUT if used | own terms, 2026-12-07 | "Create songs, speech, and other works with the voicebank, and publish or sell them, including commissions, games, advertising, and ad revenue." Also allows use as a guide vocal converted by another model, then sold | L2 | Clear with credit |
| CHiAKi vocoder | OUT if used | Apache 2.0; data VocalSet CC BY 4.0, NIT song070 CC BY 3.0, maker's own | "Works made with the voicebank may be used commercially." | L2, L3 | Clear with credit |
| OpenUtau and its built-in RU phonemizer; our OuHeadless harness | tool (timing, pitch) | MIT | standard MIT grant, "to deal in the Software without restriction" | U8 | Clear |
| hhskt RU phonemizer (Awata says it is required; a DLL sits in singers-candidates) | tool if used | MIT (GitHub API) | none beyond the licence field | U9 | Clear |
| Salamander Grand Piano v3 | OUT, SHIP (band stems, chord/melody steps) | CC BY 3.0 | "You must... keep intact all copyright notices for the Work and provide... the name of the Original Author" (Alexander Holm) | U10, U11 | Clear with credit |
| sfizz | tool | BSD-2 | standard BSD permission to use and redistribute | U12 | Clear |
| Drums (`drums.py`), synth guide parts, plate reverb | OUT, SHIP | our own numpy code; **no drum samples** | n/a | local | Clear |
| Pianist Transformer | OUT only for nocturne; skipped for jazz/pattern textures | Apache 2.0 (code and weights) | licence tag "apache-2.0"; says nothing about outputs. Pre-trained on "a massive 10-billion-token MIDI corpus" whose rights are not stated | U13 | Clear on licence; training data unknown |
| Melody, lyrics, arrangement | OUT, SHIP | written in-session with Claude (commit co-authors) | consumer terms: "we assign to you all of our right, title, and interest—if any—in Outputs." | U14 | Clear to use; weak copyright (below) |
| music21, CMUdict/pronouncing | tool | BSD-3 / MIT (package), CMUdict BSD | standard permissive grant | U15 | Clear |
| pedalboard (mix effects) | processes OUT | GPL-3.0 | "The output from running a covered work is covered by this License only if the output, given its content, constitutes a covered work." | U16 | Clear for output |
| ComfyUI and our two nodes | tool | GPL-3.0 (ComfyUI) | same GPL sentence | U16 | Clear for output |
| librosa, soundfile, mido, miditoolkit, pyloudnorm, numpy, scipy | tools | ISC/BSD/MIT (installed package metadata) | not fetched at source | local | Clear |
| ffmpeg, .NET | encoding, runtime | not checked | none | none | Not verified (no output claim expected) |
| Mel-Band RoFormer (Kim) vocal separator | CHECK | MIT | tag "license:mit" | U17 | Clear |
| anvuew de-reverb model | experiment only (`ace_pauses`), not in the current pipeline | GPL-3.0 | tag "license: gpl-3.0" | U18 | Keep out of the output chain |
| python-audio-separator | CHECK | MIT | MIT grant | U19 | Clear |
| Whisper large-v3 via faster-whisper | CHECK | MIT | MIT grant | U20 | Clear |
| GigaAM | CHECK | MIT | MIT grant | U21 | Clear |
| SongEval | CHECK (scoring) | CC BY-NC-SA 4.0 | "You are free to use, modify, and build upon it for non-commercial purposes, with attribution." | U22 | **Needs permission** if used in a commercial service, even only to check |
| MuQ weights (used by SongEval) | CHECK | CC BY-NC 4.0 | "The model weights... are released under the CC-BY-NC 4.0 license." | U23 | Same as SongEval |
| audiobox-aesthetics | CHECK | CC BY 4.0 (mostly) | "The majority of audiobox-aesthetics is licensed under CC-BY 4.0" | U24 | Clear with credit |
| torchcrepe | CHECK | not checked | none | none | Unknown |
| React, react-dom, Radix, shadcn, clsx, tailwind-merge, Tailwind, tw-animate-css | SHIP | MIT | "Permission is hereby granted, free of charge..." | U25, local node_modules | Clear with notice: **`dist/` has no copyright notices** |
| class-variance-authority | SHIP | Apache 2.0 | package licence | local | Clear with notice |
| Golos Text and Literata fonts | SHIP | OFL 1.1 | OFL allows bundling and redistribution with the licence included | U26 (Literata; Golos from local package) | Clear with notice |

### URLs
- U1 https://huggingface.co/ACE-Step/Ace-Step1.5/raw/main/README.md and https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/LICENSE
- U2 https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/raw/main/README.md (the closest Qwen3 card; I did not verify which exact encoder is in the ACE checkpoint)
- U3 https://raw.githubusercontent.com/hhskt/Awata_Weak/main/README.md (says "Commercial Use of Voicebank Allowed: Yes")
- U4 https://github.com/openvpi/vocoders/releases/tag/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02 (release published 2025-02-27; NOTICE.txt in the zip says the same)
- U5 https://zenodo.org/api/records/4916302
- U6 https://raw.githubusercontent.com/M4Singer/M4Singer/master/dataset_license.md
- U7 https://zunko.jp/kiridev/login.php
- U8 https://raw.githubusercontent.com/stakira/OpenUtau/master/LICENSE.txt
- U9 https://api.github.com/repos/Megageorgio/hhskt_ru_phonemizer
- U10 https://raw.githubusercontent.com/sfzinstruments/SalamanderGrandPiano/master/README.md
- U11 https://creativecommons.org/licenses/by/3.0/legalcode.txt
- U12 https://raw.githubusercontent.com/sfztools/sfizz/develop/LICENSE
- U13 https://huggingface.co/yhj137/pianist-transformer-rendering/raw/main/README.md
- U14 https://www.anthropic.com/legal/consumer-terms (if the drafts came through API or commercial terms, those apply instead; not checked)
- U15 https://raw.githubusercontent.com/cuthbertLab/music21/master/LICENSE and https://raw.githubusercontent.com/cmusphinx/cmudict/master/LICENSE
- U16 https://www.gnu.org/licenses/gpl-3.0.txt
- U17 https://huggingface.co/api/models/KimberleyJSN/melbandroformer
- U18 https://huggingface.co/anvuew/dereverb_mel_band_roformer/raw/main/README.md
- U19 https://raw.githubusercontent.com/nomadkaraoke/python-audio-separator/main/LICENSE
- U20 https://huggingface.co/Systran/faster-whisper-large-v3/raw/main/README.md
- U21 https://raw.githubusercontent.com/salute-developers/GigaAM/main/LICENSE
- U22 https://raw.githubusercontent.com/ASLP-lab/SongEval/main/README.md
- U23 https://huggingface.co/OpenMuQ/MuQ-large-msd-iter/raw/main/README.md
- U24 https://huggingface.co/facebook/audiobox-aesthetics/raw/main/README.md
- U25 https://raw.githubusercontent.com/facebook/react/main/LICENSE
- U26 https://raw.githubusercontent.com/google/fonts/main/ofl/literata/OFL.txt
- L1 the Awata `readme.txt` shipped in the installed bank (saved as `awata-readme-bundled`; it has the dataset list)
- L2 CHiAKi `terms.txt` shipped in the bank (`chiaki-terms-bundled`)
- L3 CHiAKi vocoder `NOTICE.txt` (`chiaki-vocoder-notice-bundled`)

**Training-data risk**
- **ACE-Step:** the maker claims licensed, royalty-free/public-domain and synthetic (MIDI-rendered) data. No track list is given, and I found no independent check. Its own disclaimer warns of "unintentional copyright infringement due to stylistic similarity" and asks users to "clearly disclose AI involvement".
- **CHiAKi:** training data is stated for the vocoder only. The voicebank's acoustic model data is not stated in the files I read.
- **Awata:** see above.

**Failed fetches** (logged): EUR-Lex pages (HTTP 202, empty; I used the EU Publications Office copy instead), nysenate.gov §396-b (403, so New York is from law-firm summaries), and README 404s for openvpi/vocoders, hhskt and one Pianist Transformer URL.

### Law summary

**United States**
- **Copyright:** human authorship is required. The DC Circuit affirmed this in 2025, and the Supreme Court declined review on **2 Mar 2026** ([Mayer Brown](https://www.mayerbrown.com/en/insights/publications/2026/03/supreme-court-denies-review-in-ai-authorship-case)).
- The [Copyright Office Part 2 report](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf) (Jan 2025) says prompts alone are unlikely to suffice. Human-written material that remains perceptible, and human selection, arrangement or modification, can be protected.
- **Labelling:** I found no general federal duty, but did not search FTC material thoroughly.
  - New York's synthetic-performer ad law (in force 9 Jun 2026) **exempts audio ads** ([Cooley](https://www.cooley.com/news/insight/2026/2026-01-29-new-york-enacts-synthetic-performer-disclosure-law-for-advertisements-including-those-using-generative-ai)). A jingle inside a video ad with a synthetic on-screen person is different.
  - California's AI Transparency Act (in force 2 Aug 2026, amended by SB 1000 on 30 Sep 2026) requires hidden provenance marks in AI audio from "covered providers". The 1,000,000-user threshold is gone ([MoFo](https://www.mofo.com/resources/insights/261001-california-revamps-ai-transparency-requirements)). A public paid tool may qualify.
  - A California ad law, SB 1050 (from 1 Jan 2027), was mentioned in search results. I did not check whether it covers audio.

**EU**
- **AI Act Art. 50** ([text](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50)) has applied since **2 Aug 2026**.
  - 50(2): providers of systems generating synthetic audio must mark outputs "in a machine-readable format and detectable as artificially generated".
  - [Regulation 2026/1744](http://publications.europa.eu/resource/celex/32026R1744) gave systems already on the market before 2 Aug 2026 until **2 Dec 2026**, which has now passed.
  - 50(4): deployers must disclose **deep fakes**, meaning content that "resembles existing persons, objects, places, entities or events and would falsely appear... authentic" ([Art. 3](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-3)). An invented singer in a jingle is arguably outside this; a voice imitating a real person is inside. Evidently creative works get a lighter disclosure.
  - A voluntary [code of practice](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) on marking was published 10 Jun 2026.
- **Copyright:** the AI Act does not decide it. The usual test is the author's own intellectual creation (general knowledge; I did not fetch a source).

**Russia**
- **Copyright:** Civil Code [art. 1228](https://www.consultant.ru/document/cons_doc_LAW_64629/61d6709b930465436b5adb0943843ed28ff5dd8e/) says the author is "гражданин, творческим трудом которого создан такой результат" (the person whose creative work made it). [Art. 1257](https://www.consultant.ru/document/cons_doc_LAW_64629/7dde8dbb10c5ce94297e5eb859712be091044d70/) says the same for works. Purely machine output therefore has no author.
- **[243-FZ of 26 Jul 2026](https://legalacts.ru/doc/federalnyi-zakon-ot-26072026-n-243-fz-o-podderzhke-razvitija/):** arts. 9 and 10 take effect **1 Mar 2027**.
  - Art. 9 requires the *possibility* of an AI notice on audio/visual material, on terms agreed between user and provider. It is not a mandatory label for every jingle. Sites with over 500,000 daily users in Russia must offer the option to their users.
  - Art. 10 requires providers to tell users who holds rights in results and on what terms they can access and keep them.
  - It covers models of at least 1 billion parameters.
- A bill to make labelling mandatory was reported in Aug 2026. I did not verify it.

**For client contracts:** do not promise exclusive copyright in the audio. Claim only human-made parts and record what a human wrote or chose. Here the melody and lyrics were largely model-written, so that claim is currently weak.

### A5 verdict

| Case | Today | What makes it clear |
|---|---|---|
| Free public playground | **Conditionally OK.** It ships Awata voice stems, so it must be genuinely non-commercial. A playground run as the funnel to a paid product may count as "directed towards commercial advantage" | Switch the voice to CHiAKi. Add a credits/notices page: CHiAKi, Salamander (Alexander Holm, CC BY 3.0, link), the JS and font licences, and an AI-made note |
| Songs sold to a client | **Not clear** | Switch the guide voice to CHiAKi with its own vocoder and rebuild guides and takes. Credit "Guide Vocal: CHiAKi (DiffSinger)" (a description or web page is enough) and Salamander. Disclose AI use in the contract and give no exclusive-copyright warranty |
| Paid tool where users make their own | **Not clear** | All of the above, plus: email voice@chiaki.ch (required if a charging work embeds the bank; no need to wait for approval); remove SongEval/MuQ from the service; mark outputs machine-readably (EU, and likely California); show rights and storage terms (Russia, from 1 Mar 2027); pass the credits to users |

**Smallest replacement set: one swap, Awata to CHiAKi.** The rest is credits, notices and marking.
- **Quality is the open cost.** Awata was chosen by ear, and a repo note says CHiAKi drops line 21 in RU. It needs a listening retest.
- **Keeping Awata** would need OpenVPI's permission for the vocoder and would still leave the non-commercial datasets.
- **Other banks:** the installed Oktyabrina and Daisuke banks ship `dsvocoder` folders that I did not check. Check their vocoders before treating either as a fallback.
- **Residual risk even after the swap:** ACE-Step's unaudited training data, and accidental similarity to existing songs. Screen for both before selling.
