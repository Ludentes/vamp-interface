## Verdict

**Install with care** as a lightweight, CPU-based DSP finishing pack—not as an implementation of the requested neural pipeline. It has conventional ComfyUI registration, standard AUDIO handling, useful repair/mastering utilities, and regression tests, but its “stem separation” is only heuristic DSP (`README.md:104-109`, `src/utils.py:876-1027`). The single biggest risk is **silent pipeline corruption/false success**: most nodes catch every exception and return the input, while stem-separation failure returns the original mix on all five outputs (`nodes.py:127-132`, `nodes.py:825-830`), allowing failed processing to feed conversion or training without a workflow-level error.

## Pipeline role

All nodes accept and emit core-style `{"waveform": [B,C,T], "sample_rate": int}` dictionaries. Conversion explicitly validates this contract, moves tensors to CPU, copies storage, and emits CPU float32 tensors (`src/utils.py:32-119`). Batches are generally preserved.

Useful chain: **ACE AUDIO → Music_AudioRepair → Music_NoiseRemove → Music_Compressor/Music_Reverb → Music_MasterAudioEnhancement or Music_Fix → Seed-VC/RVC elsewhere**.

- **Music_NoiseRemove:** AUDIO, mode, intensity → AUDIO (`nodes.py:43-64`).
- **Music_Compressor:** AUDIO, linear threshold, ratio → AUDIO (`nodes.py:538-564`).
- **Music_Reverb:** AUDIO, decay → AUDIO (`nodes.py:479-499`).
- **Music_MasterAudioEnhancement:** AUDIO plus denoise, optional MetricGAN+, EQ, compression/clarity, vocal, reverb and loudness controls → AUDIO (`nodes.py:986-1088`).
- **Music_Fix:** AUDIO, one of 200 genre labels → AUDIO (`nodes.py:1152-1177`, `src/genre_presets.py:149-154`).
- **Music_StemSeparation:** AUDIO → VOCALS/DRUMS/BASS/MUSIC/OTHERS AUDIO (`nodes.py:781-824`). **This is not Mel-Band RoFormer**; it repeatedly applies STFT masks and median filtering (`src/utils.py:924-1020`).
- **Music_StemRecombination:** five AUDIO inputs and five volume controls → AUDIO (`nodes.py:842-895`).

Additional utilities are resampling, mid/side widening, LUFS normalization (AUDIO plus measured pre-normalization LUFS), three-band EQ, gain, two-input mixing, and trimming; repair additionally returns a text report (`nodes.py:163-181`, `nodes.py:317-376`, `nodes.py:652-769`).

Sample-rate conversion uses polyphase resampling and preserves duration metadata (`src/utils.py:287-327`). Mixer and recombination resample secondary inputs to the first/vocals rate (`nodes.py:688-699`, `nodes.py:909-959`), with mono broadcasting and independent batch headroom (`src/utils.py:677-729`, `src/utils.py:1030-1084`).

Notable audio bugs:

- Reverb normalizes **each channel independently**, potentially changing stereo balance (`src/utils.py:552-581`).
- Master “phase correction” automatically inverts the right channel whenever correlation is below `-0.3`; deliberately anti-correlated/wide material can therefore be destructively altered (`src/stereo_enhance.py:71-81`).
- Stem processing computes four separate, unnormalised STFT reconstructions and only places the residual in “others”; it is unsuitable as a clean vocal extractor for VC/training (`src/utils.py:924-1020`).

No singer diarization, Mel-Band RoFormer, Seed-VC, RVC inference, or RVC training node is present.

## Security and supply chain

- **No automatic installer or import-time download found.** Startup imports and registers nodes only (`__init__.py:5-38`); heavy AI dependencies are deferred (`src/enhanced_master_audio.py:12-33`). No `install.py`, prestartup script, JS extension, PromptServer route, telemetry, subprocess/shell execution, `eval`/`exec`, pickle/joblib, or explicit `torch.load` was found in the 27-file snapshot.
- Enabling `ai_enhance` triggers `snapshot_download(repo_id="speechbrain/metricgan-plus-voicebank")` through Hugging Face Hub, then SpeechBrain `from_hparams` (`src/enhanced_master_audio.py:172-191`). **No revision, commit, hash, allow-list, or offline-only option is supplied**, so this is the main supply-chain weakness. The endpoint is Hub-default rather than hard-coded. Third-party checkpoint deserialization safety, including `weights_only`, is **not verified** because that implementation is not vendored.
- Downloads and directories are confined to `ComfyUI/models/MusicEnhance`, with a pack-local `models` fallback (`src/enhanced_master_audio.py:35-45`, `src/enhanced_master_audio.py:172-190`). No writes outside those locations were found.
- Dependencies are manually installed, not auto-installed (`README.md:61-91`). Core and AI requirements are broad, unhashed lower bounds (`requirements.txt:1-5`, `requirements-ai.txt:1-4`).
- CI uses mutable action tags `actions/checkout@v4` and `Comfy-Org/publish-node-action@v1`, with the registry token passed to the latter (`.github/workflows/publish.yml:20-28`).
- The README embeds a remote Somora image (`README.md:1`); this is documentation rendering traffic, not node telemetry.

## Correctness and compatibility

The pack uses the **legacy/V1 class schema**—`INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, and mappings—not the V3 `io.ComfyNode` API (`nodes.py:43-62`, `__init__.py:23-57`). These are conventional APIs, but actual loading on ComfyUI v0.45–v0.49 is **not verified** statically. `comfy.utils.ProgressBar` has a fallback (`src/utils.py:25-29`, `src/utils.py:122-148`).

Nearly all DSP is NumPy/SciPy on CPU; GPU waveform input is synchronously copied to CPU (`src/utils.py:61-63`). The optional enhancer is cached globally for the process lifetime (`src/enhanced_master_audio.py:47`, `src/enhanced_master_audio.py:144-193`), with no explicit device placement, unloading, `comfy.model_management`, or cache clearing. Thus GPU-memory leakage is not established, but host/model memory retention and lack of ComfyUI resource coordination are real.

Error swallowing is systemic: denoise, AI channel processing, mastering, and most node wrappers return original audio after exceptions (`src/enhanced_master_audio.py:239-255`, `nodes.py:1145-1149`). `Music_Fix` is a better exception because it raises a contextual error (`nodes.py:1173-1179`).

Broad dependency lower bounds can upgrade NumPy/SciPy/SpeechBrain/Hugging Face Hub independently of a tested ComfyUI environment (`requirements.txt:2-5`, `requirements-ai.txt:3-4`). Torch is correctly not directly reinstalled (`requirements.txt:1`), but compatibility with torch 2.9 and the target core is not tested here. Long-file chunking is absent; the advertised ten-minute limit is only unused configuration (`src/config.py:11-12`), while heuristic separation repeatedly allocates and reconstructs STFTs (`src/utils.py:924-1004`). No material Windows-only runtime assumption was found.

## Maintenance and licence

Code is **MIT**, copyright Jean Kássio (`LICENSE:1-21`), permitting commercial use with notice. The snapshot contains **no licence for the downloaded MetricGAN+ model or its training data**; commercial-use permission is therefore **not verified** and must be checked before enabling AI enhancement. No vendored third-party source was identified, so missing vendored attribution is not an issue.

There are 25 standard-library `unittest` cases covering registration, AUDIO layout, resampling, mixing, DSP, repair, limiter, and presets (`tests/test_audio_tools.py:60-281`). They were **not run**. There are no real ComfyUI integration, optional-model, download-integrity, or long-audio tests. Version 1.1.0 is declared (`pyproject.toml:1-12`, `README.md:125`), and registry publishing is configured; activity beyond the supplied 2026-10-15 shallow snapshot is **not verified**.

## What to upgrade or replace

1. **Replace heuristic separation** with a maintained Mel-Band RoFormer node using pinned model revisions/hashes; add separate Seed-VC/RVC, diarization, and training components. Do not use these five heuristic stems for voice training.
2. **Make failures visible:** raise by default or return an explicit success/report output; never return the original mix on every stem.
3. **Secure and manage AI models:** pin a full Hub commit and expected files/hashes, support offline/local-only models, document model/data licences, and integrate explicit device placement and `comfy.model_management` unloading.
4. **Fix DSP correctness:** use stereo-linked reverb gain and optional tail output; remove automatic polarity inversion; add chunked processing and enforce configurable duration/memory limits.
5. **Harden compatibility:** test legacy registration against the exact target cores or migrate to V3, use tested dependency constraints without replacing ComfyUI’s torch, and add CI for Python 3.12/torch 2.9, batches, multichannel audio, long files, and optional AI downloads.
