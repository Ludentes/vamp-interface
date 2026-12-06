# Verifying the ComfyUI music guide

A checklist to walk `comfyui-basics-music.md` end to end after its
2026-12-06 rewrite. Some steps check claims that came from the community
and were not reproduced by us; those are marked **(unverified)**. Note
results inline and fix the guide where reality differs.

Run on a machine with nothing else on the GPU: the local 5090 (start
ComfyUI with the capped command from the guide) or the 3090 shard
(see `docs/runbooks/comfyui-windows-shard.md`). The shard gives the
number new devs will actually see.

## Happy path

1. **Version.** `grep __version__ comfyui_version.py` prints ≥ 0.12.0.
2. **Download.** Run the guide's `hf download` from `models/`. Expect
   `models/checkpoints/ace_step_1.5_turbo_aio.safetensors`, ~10 GB, and
   **no** `models/checkpoints/checkpoints/` folder.
3. **Template.** Left sidebar → Templates → search "ACE-Step 1.5 Music
   Generation AIO". It opens without a "missing models" warning. Note
   which category it sits in (Audio vs Music & SFX).
4. **Graph matches the walkthrough.** Nodes present: CheckpointLoader­
   Simple, TextEncodeAceStepAudio1.5, EmptyAceStep1.5LatentAudio,
   ModelSamplingAuraFlow (3), ConditioningZeroOut, KSampler (8 steps,
   cfg 1, euler/simple), VAEDecodeAudio, SaveAudioAdvanced, two
   PrimitiveNodes (seconds, seed).
5. **First song.** Ctrl+Enter. A FLAC appears in `output/audio/` and
   plays in the node. Record wall time for the first run (includes load)
   and a second run with a new seed.
6. **Speed claim (unverified).** On the 3090 the second run should take
   roughly 20 s or less for the 120 s default. Write the real number
   into the guide's *Why this model* paragraph.
7. **Musical controls.** Same seed and tags, change `bpm` 120 → 90 and
   `keyscale`. The song audibly slows and changes key.

## Audio-to-audio exercise

8. Build LoadAudio → VAEEncodeAudio → KSampler `latent_image` as the
   guide describes; turn `generate_audio_codes` off.
9. Denoise 0.3: same song, shifted timbre. 0.5: recognizable melody,
   new arrangement. 0.8: mostly new. **(unverified)** If 0.3–0.5 gives
   silence or mush, try with `generate_audio_codes` on and update step 3
   of the exercise accordingly.
10. Variation: ReferenceTimbreAudio on the conditioning with an empty
    latent at denoise 1. Output should borrow the reference's sound.

## Presenting

11. File → Export (API) produces an `.api.json`. Drag it back onto an
    empty canvas: it loads. Note whether it is auto-laid-out or stacked.
12. Comfy logo menu → Enter app mode. Expose `tags`, `lyrics`, `bpm`;
    output the audio. Generate from the app form. It appears in the Apps
    sidebar.

## Optional YuE2 exercise

13. Open *YuE2 Text to Music*, download the 3.7 GB file its note lists.
    Generate once; record time and peak VRAM (`nvidia-smi`).
14. Edit a few notes in the ABC output, re-render with the same seed.
    The change is audible. If the template's subgraph doesn't expose the
    ABC text for editing, document where to find it.

## Edge cases

15. Mismatch `duration` (encoder) and `seconds` (latent) on purpose by
    unlinking the primitive: note what goes wrong, and add a one-line
    warning to the guide if it's non-obvious.
16. Empty lyrics with instrument-only tags: confirm it gives an
    instrumental (ACE-Step) as the guide says.
17. A stale ComfyUI (< v0.36): the YuE2 template should report missing
    nodes; the guide's version table explains why.
