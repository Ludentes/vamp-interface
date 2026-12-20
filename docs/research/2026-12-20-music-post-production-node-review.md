---
status: live
topic: music-generation
---

# Music post-production node packs: static review

Follow-up to `2026-12-19-ace-music-flash-nerdy-rodent-comparison.md`. Nerdy Rodent's pipeline after ACE Music Flash
is: separate vocals → (optional) find the singer → clean up and mix → convert the voice (Seed-VC or RVC) → (optional)
train RVC on your own singing. None of it is core ComfyUI. We cloned the packs, pinned commits, and had each one
reviewed statically (read-only Kimi K3.1 Pro, one reviewer per pack, same brief), then spot-checked the load-bearing
claims ourselves. **Nothing was installed or run.** Sources, pins, full reviews:
`docs/research/sources/2026-12-20-music-post-nodes/`.

## Packs reviewed

| Pack | Commit (date) | Size | Role | Verdict |
|---|---|---|---|---|
| NexusFred/ComfyUI-NexusTools ★4 | 321653c (2026-12-13) | 21k py LOC | Mel-Band separation, 4 diarization backends, mixer + FX, **CosyVoice3** voice changer | Install with care, loopback only |
| jeankassio/ComfyUI_MusicTools ★160 | 27b4e05 (2026-10-15) | 4.6k | CPU DSP: denoise, compressor, reverb, master, 200 "Music Fix" genre presets, heuristic stems | Install with care; never use its stem separation |
| diodiogod/TTS-Audio-Suite ★1.3k (RVC path only) | 3268e15 (2026-12-18) | 466k (whole pack) | RVC conversion, dataset prep, training, index | Install with care, ideally a disposable env |
| kijai/ComfyUI-MelBandRoFormer ★270 (alternative separator) | 92c8685 (2026-01-31) | 0.8k | Mel-Band RoFormer vocals/instruments | Fine for experiments; tiny and readable |
| billwuhao/ComfyUI_Seed-VC ★70 (alternative Seed-VC) | 02c0cb8 (2025-06-11) | 13k | Seed-VC conversion | Stale; use only with care |

## Findings that change what we'd tell a learner

- **NexusTools has no Seed-VC and no RVC.** Its voice changer is CosyVoice3: mono 24 kHz, **refuses inputs over
  30 s**, batch 1. Checked: no `seed`/`vc` module among its registered nodes. Nerdy Rodent's Seed-VC node comes from
  another pack we could not identify. The "singing pitch octave" control he shows is not in billwuhao's or
  ethanfel/ComfyUI-Timbre-Transfer (both grepped). Open item.
- **Errors pass silently ("fail open") in two of the three packs he uses.** If MusicTools' stem separation crashes,
  it returns the original mix on all five outputs (verified `nodes.py:825-830`), and most of its other nodes hand
  back their input unchanged. TTS-Audio-Suite's RVC adapter returns the *unconverted* audio on any exception
  (verified `engines/adapters/rvc_adapter.py:187-193`), and the voice-changer node returns a second of silence on
  outer failures. A broken run therefore looks like "RVC didn't do much". **Teach learners to read the console.**
- **Batch size 1 everywhere.** Every pack either silently takes batch item 0 (kijai `nodes.py:92`, NexusTools
  separation) or mixes batch members together (TTS-Audio-Suite `np.squeeze`). One song per run.
- **Sample rates change silently.** Separation outputs 44.1 kHz whatever came in. Seed-VC works at 22.05 or 44.1 kHz and
  outputs mono. CosyVoice3 works at 24 kHz. RVC outputs the checkpoint's rate. All emit standard core AUDIO dicts, so they
  chain, but stereo is lost at the voice-conversion stage.
- **MusicTools' "stem separation" is DSP masking, not a neural separator.** Use Mel-Band RoFormer (kijai or
  NexusTools) to get vocals; MusicTools is for the clean-up/mix stage only. Its "Music Fix" is a genre preset chain.
- **Model downloads are mostly unpinned.** TTS-Audio-Suite (RVC voices, HuBERT, RMVPE, pretrains), MusicTools
  (MetricGAN+ via `snapshot_download`), Seed-VC and kijai (manual `main`-branch links) have no hashes. NexusTools'
  Windows setup is the exception: revision-pinned and SHA-256 checked, except the pyannote archive.
- **Unsafe deserialization is mostly fine on our stack.** NexusTools and TTS-Audio-Suite's RVC path use
  `weights_only=True`, and kijai uses core `load_torch_file`. billwuhao's Seed-VC calls `torch.load` with no
  `weights_only` argument. On torch ≥ 2.6 that defaults to safe, so on our torch 2.9 the risk is *load failures*
  of legacy checkpoints, not code execution.
- **Installers that change the shared environment.** TTS-Audio-Suite's `install.py`, run by ComfyUI Manager,
  pip-installs many loosely pinned packages, does unpinned git installs, and can uninstall and reinstall FAISS. It
  replaces torch only when the current one is missing or incompatible (checked `install.py:440-525`). When it does,
  it maps CUDA 12.8+ to `cu124`, which is wrong for a 5090. NexusTools' setup is Windows-only and opt-in. The others
  have no installer.
- **HTTP routes.** NexusTools adds ~23 unauthenticated routes: 4 GiB video upload, cache deletion, frame export, and
  an "open with default app" route. TTS-Audio-Suite adds a training-progress route that leaks filesystem paths. Both
  are fine on `--listen 127.0.0.1`; never expose such a ComfyUI to a LAN or tunnel without auth.
- **Licences.** The code is MIT or Apache, except kijai's pack: `pyproject.toml` names a LICENSE file that does not
  exist. Weight licences are **not established** for any of them: CosyVoice, ERes2Net, MetricGAN+, Seed-VC/BigVGAN,
  RVC community voices, HuBERT variants. SortFormer is under the NVIDIA Open Model License.
- **Node API generation.** NexusTools is pure V3 schema (`comfy_api.latest`). The other four use the legacy
  `INPUT_TYPES` / `NODE_CLASS_MAPPINGS`, which still works but is a maintenance signal.

## Reviewer claims we rejected

- *kijai: "biggest risk is VRAM exhaustion, inference not under `inference_mode`/`no_grad`"*: wrong in practice.
  ComfyUI wraps every node's execution in `torch.inference_mode()` (`~/w/ComfyUI/execution.py:759`, core eee59185f), so no
  autograd graph is kept. Whole-song GPU buffers (input + vocals + counter) remain and are modest.

## How these pipelines are built (for the guide)

- **Loader → custom handle → worker** is the universal pattern: `MelBandRoFormerModelLoader → MELROFORMERMODEL →
  Sampler`, `Load RVC Character Model → RVC_MODEL`, `RVC Engine → TTS_ENGINE → Voice Changer`. The handle is a
  pack-specific wire type, so packs do not interoperate except through **AUDIO**.
- **AUDIO is the lingua franca**: `{"waveform": [B, C, T] float tensor, "sample_rate": int}`. All five packs
  read and write it correctly for B = 1.
- **FX as config, not as audio**: NexusTools' FX Loader emits a settings object consumed inside Mixer or Voice
  Changer. MusicTools does the opposite: every effect is an AUDIO→AUDIO node. The second is easier to teach.
- **VRAM**: only NexusTools uses `comfy.model_management` cleanly. TTS-Audio-Suite edits private internals
  (`current_loaded_models`). Seed-VC and MusicTools keep models in globals. Expect to need
  "Free model and node cache" between stages on a 24 GB card.

## Recommended first reviewed pipeline (to try, not yet run)

1. ACE-Step 1.5 or ACE Music Flash → AUDIO (core).
2. **kijai/ComfyUI-MelBandRoFormer** for vocals/instruments. It is the smallest and most readable, has no network code,
   and loads through core. Fetch a pinned revision of the safetensors and record its SHA-256. (NexusTools is the choice
   if you want diarization and its mixer, at the cost of a 4-star, 0.1.0 pack with a large route surface.)
3. **MusicTools** NoiseRemove → Compressor → Reverb → Music_Fix on the vocal stem. Leave `ai_enhance` off, since that is
   the unpinned download.
4. Voice conversion: **RVC via TTS-Audio-Suite**, installed with `pip install -r requirements.txt -c <constraints
   pinning our torch/numpy/transformers>`, **not** through Manager's `install.py`. *(Correction from the
   2026-12-20 shard run: requirements.txt alone is incomplete. The RVC stack (librosa etc.) must be added; see
   `2026-12-20-music-pipeline-shard-run.md`.)* Alternatively Seed-VC (billwuhao) for
   zero-shot, accepting staleness.
5. MusicTools StemRecombination or Mixer: converted vocals + instruments → master.

## What needs upgrading (ranked)

1. Fail closed. Wrap or patch MusicTools and the RVC adapter so errors raise. Otherwise every quality judgement of the
   pipeline is suspect.
2. Pin and hash every model we download (separator, RVC base models, HuBERT, RMVPE), and record the hashes beside the workflow.
3. Install TTS-Audio-Suite into a cloned ComfyUI venv first, with a constraints file, and diff `pip freeze` before and after.
4. Long-song handling: CosyVoice3 caps at 30 s, and Seed-VC truncates the reference at 25 s. Chunk and crossfade, or stay
   with RVC (which chunks internally).
5. Identify Nerdy Rodent's actual Seed-VC pack: his workflow file, if he publishes one.

## Open items

- Nothing here has been executed. Next step is a memory-capped local run (or a shard run) of the five-step pipeline
  above on one ACE-Step song, timing each stage and confirming the fail-open behaviour with a deliberately missing model.
- Weight licences for any commercial use.
