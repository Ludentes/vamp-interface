## Verdict

**Install with care for experimental vocal separation, not production use.** The pack is small, performs no automatic downloads or installation, and uses the standard AUDIO contract, but it supports only one hard-coded checkpoint architecture and has significant batch, resampling, portability, and memory-management weaknesses. The single biggest risk is **VRAM exhaustion on music-length inputs**: inference is not wrapped in `torch.inference_mode()`/`no_grad()`, and chunk results with autograd history are accumulated into `vocals`, potentially retaining computation graphs and activations across an entire song (`nodes.py:119-121`, `nodes.py:126-147`). Offloading the model afterward does not release those saved activations (`nodes.py:151-164`).

## Pipeline role

Only two nodes are registered (`nodes.py:169-176`):

- **Mel-Band RoFormer Model Loader:** selects any listed file from `models/diffusion_models`, constructs a fixed stereo, one-stem, 44.1 kHz configuration, and strictly loads its state dict (`nodes.py:26-68`). It returns custom type `MELROFORMERMODEL` (`nodes.py:35-38`).
- **Mel-Band RoFormer Sampler:** accepts that model plus `AUDIO`; returns `vocals` and `instruments` as `AUDIO` (`nodes.py:72-85`). It reads `audio["waveform"]` as `[B,C,T]` and `audio["sample_rate"]`, and emits dictionaries containing `{"waveform": [1,2,T] tensor, "sample_rate": 44100}` (`nodes.py:87-105`, `nodes.py:158-167`). Thus it **does satisfy the core AUDIO dictionary contract**, subject to the batch limitation below.

The intended chain is ACE Music Flash AUDIO → sampler, with the loader supplying the model → vocals into diarization/effects/conversion and instruments into music processing. The supplied example instead demonstrates LoadAudio → sampler → PreviewAudio (`example_workflows/melband_example.json:42-67`, `example_workflows/melband_example.json:104-149`, `example_workflows/melband_example.json:182-214`). No diarization, de-hiss, compressor, reverb, “music fix,” Seed-VC/RVC conversion, or RVC training nodes are present.

Audio handling details:

- Mono is duplicated to stereo (`nodes.py:96-100`); stereo is supported, but other channel counts eventually fail the model assertion (`model/mel_band_roformer.py:414-419`).
- Non-44.1 kHz input is resampled to 44.1 kHz, and outputs remain at 44.1 kHz rather than being restored to the input rate (`nodes.py:94-104`, `nodes.py:158-165`).
- **Batch bug:** `audio_input[0]` silently discards every batch item except the first; both outputs consequently have batch size one (`nodes.py:92`, `nodes.py:105`, `nodes.py:158-165`).
- **Resampling bug:** the padding decision continues to use the pre-resampling `audio_length` (`nodes.py:92`, `nodes.py:102-113`). At sufficiently high input sample rates this can request reflect padding larger than the resampled signal and crash; near the eight-second threshold it also selects inconsistent boundary handling.

## Security and supply chain

- **No local auto-installer:** `__init__.py` only imports the node registrations (`__init__.py:1-3`). Importing the pack does initialize torch/torchaudio and query global compute/offload devices (`nodes.py:1-16`), but does not construct or download a model.
- **No runtime network calls or model auto-downloads** were found. The README instructs manual installation from `https://huggingface.co/Kijai/MelBandRoFormer_comfy/tree/main` (`readme.md:5-9`). This URL is **not revision-pinned and no hash is supplied**, so model provenance/integrity depends on manual verification.
- Checkpoint loading delegates to ComfyUI’s `load_torch_file` (`nodes.py:14`, `nodes.py:67-68`). There is no direct `torch.load`, pickle, joblib, `eval`, or `exec` in the pack. The example uses `.safetensors` (`example_workflows/melband_example.json:36-38`), but the loader does not restrict selection to that format; safety of other formats depends on the host core implementation and is **not verified**.
- No subprocess/shell execution, telemetry, explicit filesystem writes, JavaScript extensions, PromptServer routes, or path-handling server endpoints were found in the supplied tree; runtime behavior of dependencies is not verified.
- **CI supply-chain exposure:** publishing uses mutable major-version tags `actions/checkout@v4` and `Comfy-Org/publish-node-action@v1`, with a registry access token (` .github/workflows/publish.yml:19-25`). Pinning actions to commit SHAs would reduce tag-compromise risk. This workflow is CI-only, not an installer.

## Correctness and compatibility

- The autograd issue above is compounded by whole-track GPU buffers for input, vocals, and overlap counters (`nodes.py:119-123`). The only unloading is direct `.to(device)`/`.to(offload_device)` (`nodes.py:126`, `nodes.py:151`); there is no `try/finally`, so exceptions can leave the model on GPU, and no explicit cache cleanup.
- The loader’s architecture is entirely hard-coded and requires `strict=True`; differently configured Mel-Band RoFormer checkpoints will fail rather than being negotiated from checkpoint metadata (`nodes.py:41-68`).
- Nodes use the **legacy class-based API**—`INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, and `NODE_CLASS_MAPPINGS`—not the V3 `io.ComfyNode` schema (`nodes.py:26-38`, `nodes.py:72-85`, `nodes.py:169-176`). This is not inherently broken, but compatibility with core v0.45–v0.49 is **not verified**. The example records core 0.3.51/0.3.43, not the target versions (`example_workflows/melband_example.json:64-67`, `example_workflows/melband_example.json:227-230`).
- Only `rotary_embedding_torch` and `einops` are declared, with no versions or hashes (`requirements.txt:1-2`, `pyproject.toml:6`). They do not directly pin or conflict with torch/numpy/transformers, but torch, torchaudio, numpy, and tqdm remain undeclared host assumptions (`nodes.py:1-7`, `model/mel_converter.py:1`).
- Code path lookup uses portable `folder_paths` APIs (`nodes.py:31`, `nodes.py:67`), but documentation uses a Windows backslash path (`readme.md:9`) and the example’s model widget contains `MelRoFormer\MelBandRoformer_fp16.safetensors` (`example_workflows/melband_example.json:36-38`), which may need correction on Linux.

## Maintenance and licence

- `pyproject.toml` declares `license = {file = "LICENSE"}`, but **no LICENSE file exists in the supplied tree** (`pyproject.toml:5`; repository inventory). Therefore code licensing and commercial-use permission are **not verified**.
- No model licence or commercial-use terms are included for the manually downloaded Hugging Face checkpoints (`readme.md:5-9`); commercial use is consequently **not cleared by this pack**.
- Vendored/model-derived code has source attribution to KimberleyJensen (`readme.md:3`, `model/mel_band_roformer.py:1`), and the mel routines say they come from librosa (`model/mel_converter.py:3`), but no upstream copyright or licence notices are included.
- No tests or test configuration are present; the only workflow publishes releases (`.github/workflows/publish.yml:1-25`). The snapshot is version 1.0.2 (`pyproject.toml:4`); activity after the supplied 2026-01-31 commit is **not verified**. The description incorrectly says “wrapper nodes for WanVideo,” suggesting copy-paste maintenance (`pyproject.toml:3`).

## What to upgrade or replace

1. **Fix inference memory first:** wrap the complete processing loop in `torch.inference_mode()`, offload in `try/finally`, and add long-track VRAM tests. For long songs, consider CPU/streaming accumulation rather than several full-length GPU buffers (`nodes.py:119-151`).
2. **Fix AUDIO semantics:** process every batch item and stack outputs, explicitly reject or downmix unsupported channel counts, and recompute length after resampling before padding (`nodes.py:92-113`). Add mono/stereo, batch-two, 48/96 kHz, short-file, and chunk-boundary tests.
3. **Harden model supply:** provide immutable Hugging Face revisions and SHA-256 hashes, document checkpoint/code licences, and restrict or clearly validate supported checkpoint formats and configurations (`nodes.py:41-68`, `readme.md:5-9`).
4. **Validate target ComfyUI compatibility:** test legacy registration on core v0.45–v0.49 or migrate to V3, and replace the old example with a Linux-safe, target-version workflow (`nodes.py:169-176`, `example_workflows/melband_example.json:36-38`).
5. **Improve release hygiene:** use compatible dependency ranges or tested lock/constraints data, pin GitHub Actions by SHA, add correctness/CI tests, include actual licence notices, and correct package documentation (`requirements.txt:1-2`, `.github/workflows/publish.yml:19-25`, `pyproject.toml:3-6`).
