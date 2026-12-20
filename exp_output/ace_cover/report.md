# ACE cover control: the guide steers ACE's melody, ACE still sings (interim, before the sweep)

Status: the node, the guides and a smoke run are done. The sweep is waiting for the shared measurement harness:
`exp_output/music_eval/report.md` does not exist yet, so per the coordinator nothing is chosen. Numbers below come
from a smoke probe: pyin on the separated vocal against the score, not the harness, with one or two seeds.

## What Kirill should listen to, in order (smoke takes, not picks)

Audio is in `exp_output/ace_cover/audio/takes/`; guides are in `exp_output/ace_cover/guides/`.

1. `umka_en_b_steady_node_cs1.00_t-none_s1_00001.flac` with its guide `guides/umka_en_s5_b_steady.flac`.
   - ACE sings our EN melody with a short intro: first vocal at about 10 s, 0.74 of frames within 50 cents.
   - The timbre reference is silence, so the voice comes from the caption.
2. `umka_ru_b_steady_node_cs1.00_t-none_s1_00001.flac` with `guides/umka_ru_s5_b_steady.flac`.
   - The RU start is fixed (first vocal at about 7 s).
   - Melody adherence is weak on these two seeds (0.16 and 0.21).
3. `umka_ru_b_chiaki_node_cs1.00_t-none_s1_00001.flac` with `guides/umka_ru_s5_b_chiaki.flac`.
   - The RU control guide (original 8-bar intro) follows the melody at 0.63, but singing starts only at 29.5 s.
4. Stock ComfyUI cover for comparison, where the guide is also the timbre reference:
   - `umka_en_b_chiaki_stock_s1_00001.flac`
   - `umka_en_a_synth_stock_s1_00001.flac`

## How ACE is controlled

ACE-Step 1.5 stays the only generator. Cover mode replaces the LM's plan (5 Hz audio codes) with the guide's codes.
- **What the guide fixes:** melody, rhythm, section layout and length. The 5 Hz LM is switched off (`generate_audio_codes=False`).
- **What still comes from the text side:** lyrics, caption, bpm, key and duration, through the text encoders as before.

### Paths tried

| Path | What it does | State |
|---|---|---|
| Stock ComfyUI "Set Reference Audio" (`ReferenceTimbreAudio`) | One latent feeds both the cover source and the timbre encoder, so the guide's voice is also the timbre reference. No strength control. | Works. Melody follows: EN 0.65–0.75, RU 0.66 with the CHiAKi guide. Timbre leak not yet measured. |
| Our node `AceStepCoverControl` (`comfyui/custom_nodes/ace_cover_control/`) | Cover source = guide; separate timbre reference (none / recording / guide; crop 3×10 s, first 30 s or full); `cover_strength` = upstream `audio_cover_strength`. | Works after the bf16 fix below. Per-step switch confirmed in the ComfyUI log (strength 0.5 → 4 cover + 4 text2music steps). |
| Upstream ACE-Step-1.5 run locally | Fallback | Not needed. |

### Upstream semantics the node mirrors

Paths are relative to the upstream clone at `2e59c9d0`.

- **Cover strength** (`audio_cover_strength` s). The guide condition is used for the first `int(N·s)` steps. The model then switches to a text2music condition: silence source, `is_covers=False`, same lyrics and timbre (`modeling_acestep_v15_turbo.py:2013-2034, 2091-2101`). The node switches with a sampler wrapper plus an object patch of `prepare_condition`. It maps each call to its step by nearest start sigma, which is exact for euler.
- **Cover noise** (`cover_noise_strength` c). The sampler starts from `t·noise + (1-t)·guide`, at the schedule sigma nearest to 1-c (`turbo.py:2050-2066`). ComfyUI can already do this with stock nodes, `KSamplerAdvanced` started at that step. The driver does it with `--noise`; it is not used yet because the raw guide latent carries the guide's timbre.
- **Timbre reference.** 30 s made of three 10 s segments, one from each third of the recording (`io_audio.py:117-170`). With no reference, the timbre is `silence_latent[:750]` (`conditioning_embed.py:47`). Upstream picks the segments at random; we take each third's centre so runs repeat.
- **Known deviation.** Upstream re-encodes the caption with the text2music instruction for the non-cover steps. ComfyUI hard-codes the cover instruction, so both phases share one encoding.
- **Still open from the review.** ComfyUI fills the chunk mask with 1.0, while upstream's `auto` mode uses 2.0 (`conditioning_masks.py:74-77`). This needs one A/B take.

### Bug found: bf16 FSQ indices

The first node takes had almost no vocal: 1–3 % of frames voiced, even with the full guide as timbre, which matches stock's inputs.

- **Cause.** ComfyUI's `FSQ.codes_to_indices` computes `sum(level·basis)` in the model dtype. In bf16, indices up to 63 999 are not exact, so decoding `tokenize → indices → get_output_from_indices` returns wrong codes.
- **Fix.** Stock and upstream both use the quantized vectors directly; the node now does the same.
- **Wider impact.** This also matters for any future code editing through indices (splicing or exporting codes), which must compute the indices in fp32.
- **Evidence kept.**
  - Test: `test_bf16_fsq_index_roundtrip_is_lossy_so_node_uses_quantized`.
  - Bad takes: `audio/superseded_bf16_indices/`.

## Guides

The keys are lowered so the vocal median sits near E4; the user found the earlier songs too high.

| Song | Transpose | Key passed to ACE | Vocal range | Median |
|---|---|---|---|---|
| EN | −8 (Bb → D) | D major | D4–D5 | F#4 (66) |
| RU | −12 (Am → Am) | A minor | G3–C5 | E4 (64) |

- **Why EN is not at E4.** Transposing EN by −9 to −11 breaks the build's accompaniment rule (the piano lands above the melody in 4 notes), so −8 was the closest legal setting.
- **How the guides are built.** From the umka_v2 drafts (Umka-only lyrics), with `build.py --tempo flat` at 65 bpm, run from a `git archive` snapshot of HEAD in `symbolic_head/`. The live `scripts/music_symbolic/` is being edited by another agent, so it was left untouched.

| Guide | Content | Intro |
|---|---|---|
| v1 `a_synth` | synth "ah" voice (formant-filtered saw, vibrato) + block-chord pads | the score's own: EN first note 13.4 s, RU 29.1 s |
| v1 `b_chiaki` | CHiAKi vocal + Salamander piano (the build's mix) | same |
| v1 `c_melody` | synth voice only | same |
| v2 `a_steady` | synth voice + steady accompaniment: bass on beats 1 and 3, 8th-note arpeggio, pad | 1 bar + pickup: EN 6.0 s, RU 6.9 s; outro 2 bars |
| v2 `b_steady` | CHiAKi vocal stem + steady accompaniment | same |
| v2 `c_trim` | synth voice only | same |

v2 was made after "first 40 seconds of very little is still weak": in cover mode the guide's form is copied, so a long intro or a sparse verse comes straight back. v1 stays as the control cell.

The score MIDI to measure against:
- v1: `guides/build_*/midi/vocal_plain.mid`
- v2: `guides/umka_*_s5_v2_score.mid`

Each take's JSON (`takes/<tag>.json`) records its `score_midi`.

## Smoke results (seed 1, or seeds 1–2; probe, not the harness)

Pyin is on the vocal separated with `vocals_mel_band_roformer`, compared frame by frame with the score MIDI. The full output is in `logs/smoke_melody_sep.txt` and `logs/smoke_start.txt`.

| Take | Within 50 c | Octave-folded | First vocal (s) |
|---|---|---|---|
| EN plain ACE reference (best of 16) | 0.056 | 0.056 | 39.8 |
| EN stock, b_chiaki | 0.746 | 0.751 | 13.8 |
| EN stock, a_synth | 0.648 | 0.662 | 15.2 |
| EN node 1.0, a_synth, timbre none | 0.638 | 0.650 | 18.5 |
| EN node 1.0, a_synth, timbre = ACE s115 vocal | 0.603 | 0.613 | 16.9 |
| EN node 0.5, a_synth | 0.545 | 0.546 | 18.2 |
| EN node 1.0, b_chiaki | 0.662 | 0.690 | 13.8 |
| EN node 1.0, b_steady, s1 / s2 | 0.744 / 0.491 | 0.761 / 0.541 | 10.6 / 10.2 |
| EN node 1.0, a_steady, s1 | 0.726 | 0.777 | — (probe unreliable) |
| RU plain ACE reference | 0.029 | 0.032 | 45.3 |
| RU stock, b_chiaki | 0.663 | 0.711 | 29.5 |
| RU node 1.0, b_chiaki | 0.626 | 0.672 | 29.5 |
| RU node 1.0, b_steady, s1 / s2 | 0.159 / 0.209 | 0.315 / 0.343 | 7.3 / 6.9 |
| RU a_synth (stock and node) | ≤ 0.07 | ≤ 0.36 | 55 (ACE barely sings) |

What this shows so far:
- **The guide controls the melody.** With a guide, takes reach 0.5–0.75 within 50 cents; the plain ACE references score 0.03–0.06 against our score.
- **The synth "ah" guide fails for RU, and the CHiAKi guide works.** A sung guide with real phonemes seems to matter.
- **The v2 guides fix the start.** Singing begins at 7–11 s, against 40–45 s for the plain references.
- **v2 hurt RU melody on two seeds.** The sweep has to separate guide effect from seed variance.
- **Timbre leak is not measured yet.** That needs the harness's speaker-embedding metric: stock vs node-none vs node-reference.

## Sweep plan (to run once the harness report exists)

Per song:
- **Guides:** `b_steady` and `a_steady`, plus `b_chiaki` as the original-intro control.
- **Strength:** 1.0 / 0.75 / 0.5, with `cover_noise` 0.
- **Timbre:** none (caption), or the ACE s115 vocal reference (`audio/refs/umka_{en,ru}_s115_00001_vocals.flac`).
- **Seeds:** 4. That is 3 × 3 × 2 × 4 = 72 takes per song at about 6 s each.
- **Stock baseline:** one per guide, 4 seeds.
- **Grow where promising:** the `low` caption (alto / chest voice), and `cover_noise` 0.2–0.3.
- **Scoring:** `python -m scripts.music_eval.evaluate`, with each take's `score_midi`.
- **Pick:** melody gate first, then AAS / recall and the start/energy-arc gate. Picks go to `exp_output/music_symbolic/finals/umka_{en,ru}_ace_cover_*.flac`.

## Files

- **Node:**
  - `comfyui/custom_nodes/ace_cover_control/{__init__.py,cover_core.py}`, copied to `~/w/ComfyUI/custom_nodes/ace_cover_control/`.
  - Tests in `tests/ace_cover/test_cover_core.py`: 32, model-free. Run with `uv run --no-project --with torch --with pytest python -m pytest tests/ace_cover -q`.
- **Review:** `review/review-node.md` plus repro scripts.
  - **Fixed:** order mask (`arange`), driver reading the saved filename from history, unique tags and staged names, `timbre_crop=full`, `noise_start_step` tie parity, empty-reference error, `/prompt` error body.
  - **Documented:** the heun mid-step limitation.
  - **Open:** the chunk-mask value.
- **Scripts in `scripts/`:**
  - `run_cover.py`: the driver.
  - `render_guides.py`, `render_guides_v2.py`: guide rendering.
  - `separate_ref.py`: vocal separation.
  - `probe_melody_smoke.py`, `probe_start.py`, `smoke_eval.sh`: smoke probes.
  - `ref_ace_aas_run_generation.py`: a copy of the AAS driver.
- **Running ComfyUI:** `systemd-run --user --unit=ace-cover-comfy -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8201 --cache-none --output-directory <repo>/exp_output/ace_cover/audio --disable-auto-launch`
