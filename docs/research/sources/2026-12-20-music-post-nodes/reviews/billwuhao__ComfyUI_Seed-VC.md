## Verdict

**Install with care**, in an isolated/locked environment and only with trusted, hash-verified models; do not deploy it unchanged. It provides one potentially useful Seed-VC conversion node with a valid mono/batch-1 ComfyUI `AUDIO` contract, but it is a 2025 snapshot with unpinned dependencies, no tests, inefficient GPU lifecycle management, and several unhandled audio edge cases. The single biggest risk is the **model supply-chain/deserialization boundary**: mutable, unhashed downloads feed checkpoint loaders without an explicit `weights_only` policy, making security and loading compatibility dependent on the installed torch version (`README.md:27-62`, `seed_vc/modules/commons.py:421`, `seedvcnode.py:137`). Runtime success on the specified ComfyUI/torch stack is **not verified**; this was static review only.

## Pipeline role

Only **`SeedVCRun` / “Seed Voice Conversion”** is registered (`seedvcnode.py:453-506`). It does not provide separation, diarization, restoration, RVC, or RVC training; it is the alternative voice-conversion stage after the processed vocal stem.

- Inputs: `source_audio`, `ref_audio` as `AUDIO`; diffusion `steps`; `speed`; CFG rate; F0 conditioning; automatic F0 adjustment; pitch shift; and model-unload toggle (`seedvcnode.py:455-467`). For singing, the node explicitly recommends `f0_condition=True` (`seedvcnode.py:463`).
- Output: one `AUDIO` dictionary, `{"waveform": [1,1,T], "sample_rate": sr}` (`seedvcnode.py:471-473`, `seedvcnode.py:497`). It can therefore feed core audio-saving or other `AUDIO` consumers.
- It accepts core `AUDIO` dictionaries and writes their waveforms to temporary WAVs (`seedvcnode.py:480-481`). `librosa.load` then resamples both inputs to **22,050 Hz normally or 44,100 Hz with F0 conditioning** (`seedvcnode.py:308-318`); Whisper features use 16 kHz (`seedvcnode.py:324-330`).
- Reference audio is silently limited to its first **25 seconds** (`seedvcnode.py:322`).
- `librosa.load` uses its default mono downmix, and output is mono. Stereo identity is not preserved (`seedvcnode.py:317-318`, `seedvcnode.py:497`).
- **Batch bug:** `.squeeze(0)` only converts batch-1 `[1,C,T]` input to `[C,T]`; batch sizes greater than one remain 3-D and are incompatible with the expected `torchaudio.save` input (`seedvcnode.py:480-481`). There is no explicit batch/channel validation.

## Security and supply chain

- No `install.py`, prestartup script, automatic pip installer, server route, JavaScript extension, or telemetry was found. Import registers mappings but imports torch/transformers and appends the pack to `sys.path` (`__init__.py:1-5`, `seedvcnode.py:1-19`, `seedvcnode.py:11-13`).
- Normal model loading uses local paths, not automatic downloads (`seedvcnode.py:60-61`, `seedvcnode.py:93-96`, `seedvcnode.py:142-154`). However, the README directs users to mutable Hugging Face `main`-branch artifacts with **no hashes or immutable revisions** (`README.md:29-62`).
- Active checkpoint loads omit an explicit `weights_only` argument: DiT checkpoints (`seed_vc/modules/commons.py:421`), CAMPPlus (`seedvcnode.py:137`), RMVPE (`seed_vc/modules/rmvpe.py:514`), and BigVGAN (`seed_vc/modules/bigvgan/bigvgan.py:481`). On older torch this exposes pickle code-execution risk; torch 2.9’s safe default may instead reject otherwise valid legacy checkpoints. Set the policy explicitly and prefer safetensors.
- Temporary voice files are created with `delete=False` and never removed (`seedvcnode.py:437-445`, `seedvcnode.py:480-481`), leaving persistent recordings and consuming disk.
- Dormant vendored DAC code downloads unhashed GitHub release weights without a timeout and writes under `~/.cache/descript` (`seed_vc/dac/utils/__init__.py:87-106`). Its `.dac` reader uses `np.load(..., allow_pickle=True)` (`seed_vc/dac/model/base.py:46-54`). Neither is reachable from the registered node.
- Optional BigVGAN CUDA compilation invokes `nvcc` via an argument list, not a shell (`seed_vc/modules/bigvgan/alias_free_activation/cuda/load.py:68-78`); the node disables that path (`seedvcnode.py:143-150`). No shell injection was found.
- All Python requirements are unpinned (`requirements.txt:1-12`), and the publishing workflow executes `Comfy-Org/publish-node-action@main`, an unpinned third-party action (`.github/workflows/publish_action.yml:17-20`).

## Correctness and compatibility

- This is legacy `NODE_CLASS_MAPPINGS` registration, not ComfyUI’s V3 schema (`seedvcnode.py:500-506`). Backward compatibility with core v0.45–v0.49 is **not verified**.
- Dependencies directly import `transformers` and `torchaudio`, but neither is declared in `requirements.txt`; conversely, heavyweight/unneeded packages such as `funasr` and `sounddevice` are listed (`seedvcnode.py:1-6`, `requirements.txt:1-12`). Unconstrained installation can alter ComfyUI’s shared numpy/transformers/audio stack.
- Fragile transformers usage includes the private `_mask_input_features` method and deprecated-style `torch_dtype` argument (`seedvcnode.py:94`, `seedvcnode.py:232-240`, `seedvcnode.py:264-272`).
- `speed` is actually a duration multiplier: it becomes `length_adjust`, and target length is `mel_frames * length_adjust`; thus `2.0` doubles duration rather than doubling playback speed (`seedvcnode.py:337`, `seedvcnode.py:482-490`).
- F0 processing has no guard for wholly unvoiced/silent source or reference audio before taking medians of empty voiced sets, allowing NaNs or invalid conversion (`seedvcnode.py:362-375`).
- Initialization always loads both DiT models, both vocoders, Whisper, CAMPPlus, and RMVPE, even when F0 is disabled (`seedvcnode.py:45-52`, `seedvcnode.py:132-154`).
- It bypasses `comfy.model_management`. With `unload_model=False`, the global `SEEDVC` retains models indefinitely; unloading merely drops the global and calls `empty_cache`, without `try/finally`, so exceptions can retain VRAM (`seedvcnode.py:452`, `seedvcnode.py:475-495`).
- No active Windows-only assumption was found. Actual RTX 3090/5090 memory use and torch 2.9 compatibility are **not verified**.

## Maintenance and licence

Code is declared Apache-2.0 (`LICENSE:1-5`, `pyproject.toml:5`). Vendored components have some attribution: NVIDIA BigVGAN/MIT (`seed_vc/modules/bigvgan/bigvgan.py:1-5`), 3D-Speaker CAMPPlus/Apache (`seed_vc/modules/campplus/DTDNN.py:1-2`), and alias-free-torch/Apache (`seed_vc/modules/alias_free_torch/__init__.py:1`). However, BigVGAN references an `incl_licenses` directory that is absent (`seed_vc/modules/bigvgan/bigvgan.py:4-5`), so third-party notice completeness is questionable.

The README supplies **no licence terms for Seed-VC, BigVGAN, Whisper, CAMPPlus, or RMVPE model weights** (`README.md:27-77`); commercial-use clearance is therefore **not verified**. No tests are present. The only CI publishes releases (`.github/workflows/publish_action.yml:1-20`). Documented activity ends with the June 2025 release (`README.md:7-9`), consistent with abandonment risk.

## What to upgrade or replace

1. **Harden acquisition and loading:** lock compatible dependencies, remove unused ones, pin model revisions plus SHA-256 hashes, document model licences, migrate to safetensors, and explicitly use `weights_only=True`.
2. **Fix lifecycle management:** lazy-load only the selected F0/non-F0 branch, integrate `comfy.model_management`, guarantee unloading with `try/finally`, and delete temporary WAVs immediately after loading.
3. **Repair the audio contract:** reject batches other than one explicitly or process each item; preserve/configure channels; resample in memory; rename `speed` to `length_adjust` or implement true tempo behavior; expose reference-duration controls.
4. **Modernize and test:** migrate to the V3 node API, remove private transformers calls, trim unreachable vendored code, and add tests for stereo/batches, silence/unvoiced F0, long-audio chunk boundaries, interruption, VRAM release, torch 2.9, and both target GPUs.
5. If those changes are not maintained upstream, **replace this pack with an actively maintained Seed-VC/RVC integration** rather than building the production pipeline on this snapshot.
