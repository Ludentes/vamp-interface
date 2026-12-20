---
status: live
topic: music-generation
---

# Music post-production pipeline: first real run on the 3090 shard

> **Correction (2026-12-20, later the same day).** The click counts in this doc come from `analyze_audio.clicks`, which
> also fires on any onset after near-silence. A gated count (`scripts/music_pipeline_shard/gated_clicks.py`) excludes
> those: the separated vocals have 2–6 real in-signal events rather than 15–21, and RVC outputs have 9–22 rather than
> 31–66. RVC still adds real clicks, but "RVC triples the clicks" overstates it. See `2026-12-20-rvc-ab-round-1.md`.
> The four silent RVC bugs found afterwards (`2026-12-20-music-studio-pipeline-design-v2.md`) also apply to every RVC
> run described here.

Follow-up to `2026-12-20-music-post-production-node-review.md` (static review). This is the first time the proposed
pipeline ran: ACE-Step 1.5 → kijai Mel-Band RoFormer → MusicTools de-hiss → RVC (TTS-Audio-Suite) → MusicTools
compressor + reverb → remix with the instrument stem → Music Fix "Classical / Solo Piano". Scripts and setup steps:
`scripts/music_pipeline_shard/` (README there). Per-node timings, pip freezes and Whisper transcripts:
`exp_output/music_pipeline_shard/` (audio is git-ignored).

Test content: a two-minute Chopin-nocturne-style piano ballad with a female vocal: a New Year song for Dasha, Umka's
lead developer (first name only, per the brief from the current-work session). One English and one Russian version,
same seed (66), Eb major, 66 bpm. The RVC voice is the pack's auto-download "Sayano" model, community-made and with no
stated licence, used only for this internal test.

## Setup

- Isolated ComfyUI **v0.49.0** under `C:\lab\music` (own uv venv: Python 3.12, torch 2.11 cu128), port 8189 on
  localhost. The shared service install (v0.45, port 8188) was not touched; models are shared through
  `extra_model_paths.yaml`.
- Packs at the reviewed commits, with each requirements file installed against a constraints file that holds
  torch/numpy/transformers. Packages added (pip freeze diff): MelBandRoFormer **+1**, MusicTools **+12**,
  TTS-Audio-Suite **+100**, the missing RVC stack **+12**. torch, numpy and transformers did not change at any step.
- Mel-Band weights: pinned HF revision `7dc5fa7`, sha256 verified.

## What broke, in order

1. **RVC failed silently on the first run.** `requirements.txt` in TTS-Audio-Suite does not list librosa (or numba,
   faiss, torchcrepe, resampy, pyworld, parselmouth, torchfcpe); its `install.py` adds them. The voice changer raised
   `ModuleNotFoundError: librosa`, caught it, and returned the input vocals. The workflow said *success*, and the
   "converted" track matched the unconverted vocal stem at **r = 0.99999** (downmixed to mono). This is the fail-open
   path the static review predicted (`engines/adapters/rvc_adapter.py:187-193`), observed on the first real run.
   Fix: `rvc_deps.ps1`.
2. **The pack's own RMVPE download is unusably slow and unsafe to interrupt.** On first use it fetches `rmvpe.pt`
   (181 MB) with plain `requests` from a mutable `main` URL. It reached 18 % in ~10 min, and an interrupted
   download leaves a partial file that later runs accept. Fix: `hf download` at pinned revision `e6d0c1a`, sha256
   `6d62215f…c4ec193` (verified). The partial file was 33 MB when replaced.
3. HuBERT (`content-vec-best`, 378 MB) and the Sayano voice auto-downloaded fine (~43 s, first run only).

## Timings (RTX 3090, 120 s song, everything in one workflow)

| Stage | Node | Seconds (warm) |
|---|---|---|
| Lyrics/plan LM | TextEncodeAceStepAudio1.5 | 5.6–6.6 (11.1 cold) |
| Diffusion, 8 steps | KSampler | 2.0–4.0 (8.3 cold) |
| Decode | VAEDecodeAudio | 0.7–1.0 |
| Vocal separation | MelBandRoFormerSampler | 8.8 |
| De-hiss | Music_NoiseRemove | 1.2 |
| Voice conversion | UnifiedVoiceChangerNode (RVC) | 3.8–5.6 |
| Compressor + reverb + mix | MusicTools | 0.5 |
| Music Fix | Music_Fix | 1.4 |
| **Whole pipeline** | | **25–32 s**; first cold run 87 s, including the HuBERT download |

So the whole chain takes well under the song's own length on a 3090. Separation is the slowest post-production stage.

## Did it sing the lyrics? (Whisper small, CPU, on the vocal stems)

- **English:** recognisable throughout ("In the dark museum halls…", "a thousand times a day", "no red alerts in the year
  to be", "Happy New Year, Dasha"). ACE-Step skipped the first chorus and half of verse 2. Whisper hears
  "Chopin" as "shulpin'"/"Chopin'".
- **Russian:** detected as Russian (p = 0.78). Most lines come through ("Ящерка греется под лампой у окна", "Бот звал её
  по имени тысячу раз на дню", "С Новым годом, Даша, — светлые дни"). Rarer words blur: «экспонаты горят» → "экспанаты
  каяльт", «алерты» → "калертов".
- **After RVC:** still the same lyrics, slightly less intelligible, as expected for a different timbre (Russian language
  confidence 0.78 → 0.64). Correlation with the input vocals is ~0 in both languages, so conversion really happened.
- Not yet judged by ear. Kirill should listen to `44_4_final_*` and `33_3_vocals_rvc_*` in `run2_en/` and `run3_ru/`.

## Lessons for the guide and the pipeline

- **"Skip Manager's installer, use requirements.txt" is wrong for TTS-Audio-Suite.** The requirements file is
  deliberately incomplete. Correct route: an isolated ComfyUI copy, then `requirements.txt` plus the RVC extras
  (`rvc_deps.ps1`) against a constraints file. Diff `pip freeze` afterwards.
- **A fail-open node needs an automatic output check.** A correlation check between the stage's input and output
  (r > 0.99 means nothing happened) caught it instantly. Worth adding as a post-run assertion in the driver.
- **Pre-stage every model with `hf download` at a pinned revision, and check the hash,** before the first run.
- MusicTools' DSP stages are cheap (~3 s total) and behaved. kijai's separator was fine (8.8 s, 44.1 kHz stereo
  stems).

## Open items

- Listening test (Kirill).
- Add an input-vs-output correlation assertion for the RVC stage to `run_prompt.py`.
- Try ACE Music Flash for the same lyrics (its checkpoint is not on the shard yet; 6.9 GB via `hf download`).
- Seed-VC branch, and RVC training on a real voice: not attempted.
