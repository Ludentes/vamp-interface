# Post-processing AI-generated songs: ACE-Step → RoFormer → RVC → mix (research, 2026-12-20)

Archive: `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-postprocessing/`. It holds `cards/` (40 cards), `fetch-log.jsonl`, `progress.md` and `.gitignore`, plus `raw/`, `text/` and `gh/` (26 GitHub-metadata JSONs), which are gitignored. One fetch failed and was logged: the RVC upstream `pipeline.py` returned 404. I used Applio's equivalent code instead. **I wrote no files outside the archive dir.** I did not write report.md; this message is the report.

## Key finding up front

Your two worst problems, RVC crackle and 2–6 kHz harshness, mostly come from what goes **into** RVC and how RVC is set, not from the mix. Fix the order first:
1. Separate with a better model.
2. De-reverb and denoise the vocal.
3. Run RVC with gentler settings.
4. Then de-click, de-ess and dynamic EQ.
5. Then mix and master to a loudness target.

Mastering cannot repair a damaged stem. Even the vendor guides agree on this (RoEx, DubSpot, Jack Righteous; all three sell products or affiliate links, so their consensus is anecdote, not measurement).

## How producers clean AI songs (Suno / Udio / ACE-Step)

**What the guides recommend**
- Clean each stem before any creative processing: gentle high-cut or spectral denoise for "watery" highs, narrow notches for metallic ringing, de-esser at 5–8 kHz, and a 2–5 kHz harshness sweep on vocals ([DubSpot, Jun 2026](https://blog.dubspot.com/mixing-ai-generated-stems-2026)).
- Check mono compatibility, because separated stems can drift in phase ([RoEx](https://www.roexaudio.com/blog/suno-stems-sound-bad-here-is-why-and-how-to-fix-them)).
- If the source is broken, regenerate it rather than master over it ([Jack Righteous](https://jackrighteous.com/blogs/guides-using-suno-ai-music-creation/reduce-ai-music-noise-fix-shimmer-hiss-in-suno-ai)).
- Typical chain: regenerate or choose a better seed → separate → repair stems (de-click, denoise, de-ess, notch) → EQ and compress → shared reverb → light bus compression (1–2 dB) → master to a target.

**ACE-Step specific**
- [ComfyUI issue #12375](https://github.com/Comfy-Org/ComfyUI/issues/12375) reported glitchy, overly loud bursts in ACE-Step 1.5 output. They were worst in **sparse/minimal** music, which is our case: a piano ballad.
- The cause was a ComfyUI tokenizer regression in v0.12.3, fixed in v0.13.0. Commenters also blamed a custom node pack (RyanOnTheInside) and the DiT not being put in `.eval()` mode, and noted that "some seeds are just terrible".
- Action: confirm the shard's ComfyUI is v0.13.0 or later, and treat seed choice as the cheapest repair. Generate 2–4 seeds and keep the cleanest.

**ACE-Step's 45 clipped samples.** I did not verify where these come from. My inference: ComfyUI audio is float, so the VAE decode probably goes slightly over 1.0 and gets clipped when the file is saved. If so, a −1 dB gain applied **before** the save node avoids the clipping entirely. Use `adeclip` only on files that are already saved.

## RVC: preventing artifacts, and cleanup after conversion

**What the settings actually do** (checked in Applio's `rvc/infer/pipeline.py`, lines 381–387):
- **protect**: on unvoiced frames, the converted features are blended with the original HuBERT features. The blend is `feats*protect + orig*(1-protect)`, and only applies when protect < 0.5. So a **lower value means more protection**, and 0.5 turns it off.
  - Applio's docs claim the opposite ("0.5 = strongest"); the code contradicts them.
  - Our 0.25 is reasonable. 0.33 is the common default.
  - Going lower keeps more of the source's breaths and consonants, along with any bleed in them.
- **index_rate**: "lowering it can reduce artifacting". Noise in the training dataset ends up in the index ([AI Hub docs](https://ai-hub-docs.vercel.app/rvc/resources/inference-settings)). For an unknown community voice like Sayano, try **0.3–0.5** instead of 0.75.
- **filter_radius**: a median filter on the pitch track, but **only for Harvest**. The TTS-Audio-Suite tooltip says this, and Applio hard-codes RMVPE/FCPE smoothing. It does nothing with rmvpe.
- **rms_mix_rate**: 0 follows the input's loudness envelope; 1 keeps the model's own. TTS-Audio-Suite's default is 0.25. Values of 0–0.25 keep quiet gaps quiet, which helps with crackle in silence.
- **f0 method**: RMVPE is "fast, decent, usually sounds a little harsh". Crepe is higher quality but "more prone to noise & artifacting" (AI Hub docs). TTS-Audio-Suite offers rmvpe, rmvpe+, crepe, mangio-crepe and fcpe. For sustained legato singing, A/B **rmvpe vs fcpe vs mangio-crepe (hop 64–128)**. Lower hop gives more accurate pitch but a higher risk of voice cracks ([Ultimate-RVC docs via search](https://huggingface.co/NeoPy/Ultimate-RVC)).
- **f0_autotune**: available in both TTS-Audio-Suite and Applio. Low strength can steady wobbly sustained notes. It is a stylistic choice.

**Splitting.** RVC already chops long audio at its quietest points (the `t_center`/`t_query` logic). Splitting on silence beforehand mainly matters for memory.
- Hypothesis, not verified: discontinuities at segment boundaries could explain some of the new clicks.
- Test: compare the timestamps of clicks against detected segment boundaries.

**Input hygiene is the main lever.** AI Hub's artifacting page lists reverb, noise, overlapping voices and low quality as the causes of "robotic, glitchy" output ([source](https://ai-hub-docs.vercel.app/rvc/resources/artifacting)). The community order is separate → denoise → de-reverb ([rentry AI cover guide](https://rentry.co/AI-Song-Cover-Guide)), and AICoverGen runs a de-reverb model on the lead before conversion.
- Our ACE vocal stem carries the model's own reverb, so a **de-reverb pass before RVC is the single highest-value change**.

**After conversion.** None of the sources give a measured chain. What practitioners do:
- de-click/de-crackle;
- de-ess and dynamic EQ in the 2–8 kHz band;
- gate or duck breaths;
- re-add stereo reverb.

Applio now has a built-in `--cleanup-mode light|speech` with `--cleanup-stage input|output` (`infer.py`:611–614). Its own docs warn that strong cleaning adds "compression artifacts".

**Our silent-failure risk** (from the 2026-12-20 node review): the TTS-Audio-Suite adapter returns unconverted audio when it hits an exception. Check correlation between input and output.

## Choosing a separator: MVSEP Multisong vocal SDR (fetched today)

| Model | Vocals SDR | Weights public? | Loads in kijai node? |
|---|---|---|---|
| MVSep Ensemble 2026.11.20 | 12.48 | No (MVSep service) | — |
| BS-RoFormer 124 bands (MVSep 2026.07) | 12.33 | No | — |
| **BS-RoFormer Leap Xe (unwa)** | **11.79** | Yes (HF/MSST) | No |
| becruily "deux" Mel-RoFormer | 11.37 | Yes | No |
| unwa Mel big beta 7 | 11.12 | Yes | No (different dims) |
| **Kim Mel-RoFormer (ours)** | **11.08** | Yes | Yes |
| unwa Kim FT2 / FT3 | 11.05 | Yes | Yes (same architecture) |

Sources: [Multisong vocals board](https://mvsep.com/quality_checker/multisong_leaderboard?sort=vocals) and filtered views for kim, unwa, becruily and gabox (all saved).

**Caveats**
- SDR is measured on real multitrack songs, not generated audio. The gain from Kim to Leap Xe is only about +0.7 dB.
- The board also ranks by "bleedless" and "fullness". The "bleedless" fine-tunes (e.g. `kim_ft2_bleedless`) trade fullness for less instrument leakage. Leakage is the RVC enemy, so they are worth an A/B.
- kijai's node hard-codes the Kim config (dim 384, depth 6, 60 bands; `nodes.py`:42–60). Anything else needs Python.

**Linux and Python options**
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (★1.6k, pushed 2026-12-14, MIT). Its model list includes:
  - BS-RoFormer vocals Resurrection/Revive (unwa), and Kim FT/FT2/FT3/bleedless;
  - **de-reverb models**: anvuew Mel de-reverb SDR 19.17, a "less aggressive" variant and a mono variant, Sucial's De-Reverb Big and Super Big, and de-reverb-echo v2;
  - **denoise**: aufr33 Mel denoise and the aggressive variant, plus Gabox denoise-debleed;
  - **karaoke** (lead vs backing): becruily, Gabox, anvuew and frazer.
- [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (★1.7k, pushed 2026-12-19, MIT) runs any of these checkpoints, Leap Xe included.
- UVR GUI (★28k) is a GUI, not a pipeline component.

## Open-source tooling (stars and last push checked today with `gh api`)

| Tool | ★ / last push | What it's good for here | Note |
|---|---|---|---|
| ffmpeg 8.0.1 (installed) | — | `adeclip`, `adeclick`, `deesser`, `adynamicequalizer`, `afftdn`, `alimiter`, `loudnorm` (EBU R128 two-pass), `stereowiden`, `aexciter` | All confirmed present locally. `deesser` is basic; `adynamicequalizer` is the better de-harsh tool |
| [spotify/pedalboard](https://github.com/spotify/pedalboard) | 6.6k / 2026-11 | Compressor, limiter, gate, EQ filters, reverb, delay; **hosts VST3/LV2 plugins on Linux** | GPL-3. Not installed. No dedicated ComfyUI node found |
| [Matchering](https://github.com/sergree/matchering) | 2.8k / 2026-12-20 | Matches a reference's RMS, frequency response, peak and **stereo width**; has its own brickwall limiter | GPL-3. ComfyUI wrappers: MuziekMagie (archived 2024) and marduk191 (0 stars) |
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | 5.3k / 2026-11 | Speech enhancement, 48 kHz | Trained on **speech**. Risky on singing (eats sustains and vibrato). Use only for noise in gaps |
| [Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) | 2.5k / **2024-12** | Speech denoise plus bandwidth extension | Speech-only, **effectively dead** |
| [Apollo](https://github.com/JusperLee/Apollo) | 452 / 2026-08 | Restores lossy-codec damage (MP3 24–128 kbps) in mid/high bands; ICASSP 2025 | Weights CC-BY-SA, `.bin` pickle. Targets codec artifacts, which may partly match "codec-like" ACE/RVC highs. Unproven on our material. ComfyUI: MultiForge wrapper (0 stars) |
| [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) | 2.0k / 2025-08 | Diffusion bandwidth extension to 48 kHz | Only useful if RVC output is band-limited (40 kHz models). Slow; can hallucinate. ComfyUI: Saganaki22 node (106 stars) |
| [SonicMaster](https://github.com/AMAAI-Lab/SonicMaster) (ICML 2026) | 216 / 2026-09 | Text-guided all-in-one restoration and mastering (reverb, clipping, EQ, dynamics, stereo) | Apache-2.0. Trained on **19 synthetic degradations**, not generative artifacts. Generative, so it can change content. HF repo ships a `random_states_0.pkl` pickle. Research-grade |
| NVIDIA A2SB | 164 / 2025-08 | Music bandwidth extension and inpainting | Non-commercial licence. ComfyUI wrapper has 4 stars |
| VoiceFixer | 1.4k / 2025-02 | Speech restoration | Stale, speech-only |
| [Applio](https://github.com/IAHispano/Applio) | 4.2k / 2026-12-20 | Best-maintained RVC: cleanup modes, autotune, formant shift | Alternative to TTS-Audio-Suite's RVC (1.3k / 2026-12-19) |
| jeankassio/ComfyUI_MusicTools | 160 / 2026-10 | CPU DSP chain (already installed on the shard) | Fails open, per our review |
| ShmuelRonen Audio_Quality_Enhancer | 73 / 2025-05 | ComfyUI node with optional pedalboard | Small, stale |

**No open model specifically targets "AI song cleanup" with published benchmarks.** The "AI de-artifact" plugins named in the vendor blogs are commercial and unbenchmarked. My search for 2025–2026 papers found general restoration work (SonicMaster, FLowHigh-based bandwidth extension, A2SB) and nothing aimed at generation artifacts.

## The commercial reference point

**iZotope RX 11** has:
- separate **De-click / De-crackle / Mouth De-click** modules;
- **Spectral Repair** (paint out individual events);
- **Dialogue Isolate** with de-reverb, real-time and multiband (vocals too);
- a rebuilt **Music Rebalance** neural separator;
- Mid/Side mode, Breath Control, De-ess, Spectral Recovery, and Loudness Optimize with streaming-codec preview.

Sources: [RX 11 upgrade page](https://www.izotope.com/en/learn/why-upgrade-to-rx-11), [Sound On Sound review](https://www.soundonsound.com/reviews/izotope-rx11-advanced).

**Ozone 12 Advanced** (about $499) adds:
- **Stem EQ**, which EQs the vocal inside a stereo mix without stems;
- **Unlimiter**, an ML model that undoes over-compression;
- Bass Control, the IRC 5 maximizer, and Master Assistant.

Source: [iZotope blog](https://www.izotope.com/community/blog/ozone-12).

**What open tools lack:**
1. Interactive spectral repair: a human removes each click visually instead of applying a global threshold.
2. A well-trained, tunable de-crackle and breath model for singing.
3. Polished true-peak limiting and codec preview.

**What a pro would do with our files:** run RX on the vocal (de-click, de-crackle, spectral repair of the worst events, de-ess, breath control), use a dynamic EQ or soothe-style resonance suppressor on 2–6 kHz, and add stereo reverb and delay sends. Then master in Ozone or by ear with a reference to about −14 LUFS and −1 dBTP, and check through a codec preview.

## Mastering targets

**Streaming (Spotify, official page, fetched today):**
- Playback is normalised to **−14 LUFS integrated** (Loud −11, Quiet −19).
- Spotify's advice: master at −14 LUFS and **≤ −1 dBTP**; if louder than −14 LUFS, **≤ −2 dBTP**.
- Quiet masters are raised only as far as true peak leaves 1 dB of headroom. Our −18 LUFS mix would just play quietly ([Spotify](https://support.spotify.com/artists/article/loudness-normalization/)).
- Other platforms' figures are not verified here (commonly quoted: Apple about −16, YouTube about −14).

**Shared privately** (Telegram, WhatsApp, file): no normalisation, and the file is often re-encoded to AAC or Opus.
- −14 to −12 LUFS with **−1 dBTP** is a safe convention.
- For a dynamic Chopin-style ballad I'd stay near −14 rather than crush it to −10.

## Recommended chain for our case

Inside ComfyUI keeps the one-click demo. The Python script does the quality-critical, scriptable part. My suggestion is to keep ComfyUI for generation, separation and RVC, and move all DSP after RVC into a Python script.

**Inside ComfyUI (shard)**

| # | Step | Settings | Effort | Risk |
|---|---|---|---|---|
| 1 | ComfyUI ≥ v0.13.0; generate 2–4 seeds and pick the cleanest | — | Low | Low |
| 2 | −1 dB gain on ACE output **before** saving, to avoid the 45 clipped samples | gain node | Low | Low |
| 3 | Separation: keep kijai + Kim, or swap in **Kim FT2 bleedless** (same architecture, loads in kijai) | — | Low | Low |
| 4 | RVC | index 0.75 → **0.4**, protect 0.33, rms_mix **0–0.25**; A/B rmvpe vs fcpe vs mangio-crepe hop 128; optional autotune at low strength | Low | Medium. Listen by ear, and check that output ≠ input because of fail-open |

**Outside ComfyUI (`scripts/music_pipeline_shard/postprocess.py`, Linux, uv)**

| # | Step | Tool and settings | Effort | Risk |
|---|---|---|---|---|
| A | Re-separate the vocal (optional upgrade) | audio-separator or MSST with **BS-RoFormer Leap Xe** or Resurrection | Medium | Low |
| B | **De-reverb and denoise the vocal before RVC** | anvuew Mel de-reverb ("less aggressive" first), then aufr33 denoise or Gabox denoise-debleed | Medium. Means splitting the workflow: ComfyUI separation → script → ComfyUI RVC, or doing RVC in Applio's CLI | Medium. Aggressive de-reverb dulls the vocal |
| C | Declip the ACE mix or instrument stem if already clipped | `ffmpeg -af adeclip` | Low | Low |
| D | Vocal repair after RVC, in order | `adeclick` (start at defaults; tune threshold by click count) → high-pass ~80–100 Hz → `adynamicequalizer` on 2–6 kHz (a few dB of dynamic cut, only when it is hot) → `deesser` or a dynamic band at 5–8 kHz → gentle compression (pedalboard Compressor, ratio 2–3, 3–4 dB gain reduction) | Medium | Low–medium. Over-de-clicking smears consonants. Verify with our `analyze_audio.py` click count and 2–6 kHz energy before and after |
| E | Breaths | Gate or expander on the vocal (pedalboard NoiseGate, slow release), or lower protect | Low | Medium. It can chop word tails |
| F | Stereo | Keep the dry vocal mono and centred; add a **stereo** reverb send (pedalboard Reverb, wet ~15–20%, pre-delay 20–40 ms) and/or a short stereo delay. Don't `stereowiden` the dry vocal | Low | Low |
| G | Mix | Sum with the instrument stem; vocal level by ear; light bus compression of 1–2 dB | Low | Low |
| H | Master | Either (a) Matchering against a well-mastered piano ballad as reference (matches width and frequency response too), or (b) pedalboard Limiter + two-pass `loudnorm` to **I = −14 LUFS, TP = −1 dBTP, LRA kept** | Low | Low (a: depends on the reference choice) |
| I | Optional experiments | Apollo on the final vocal (codec-like highs); AudioSR only if RVC output is band-limited; SonicMaster "auto" as a curiosity | Medium–high | High. Generative models can hallucinate. Judge blind against D–H |

**Gate the chain on our metrics** (clip count, click events, 2–6 kHz energy, LUFS, true peak, stereo correlation) before and after each stage, then do a blind listening pass by Kirill. Applying the reviewer-bottleneck rule: decide by the metrics where they can.

**Projects to flag:**
- Small or dead: Resemble Enhance, VoiceFixer, MuziekMagie Matchering (archived), and the 0-star MultiForge / marduk191 nodes.
- Speech-only, so off-domain for singing: DeepFilterNet, Resemble Enhance, VoiceFixer.
- Pickle checkpoints: Apollo `.bin`, SonicMaster `random_states_0.pkl`.

## What was not verified

- That ACE's clipping happens at the save step.
- Whether RVC segment boundaries line up with the new clicks.
- Seed-VC as an RVC alternative for singing (not researched).
- Apple Music and YouTube loudness figures.
- Every DSP setting above is a starting point from guides, not something we measured.
