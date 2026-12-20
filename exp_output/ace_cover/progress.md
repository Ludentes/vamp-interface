# ACE cover control: progress

## 2026-12-20 setup
- Read ACE review (report-ace-step.md), ComfyUI ace_step15.py forward/prepare_condition, model_base.py extra_conds,
  upstream turbo generate_audio (audio_cover_strength 2013-2101, cover_noise_strength 2050-2066), io_audio.py
  reference 3x10 s, conditioning_masks.py. Key fact: upstream cover with no reference_audio uses a SILENCE timbre;
  stock ComfyUI uses the guide as timbre too (leak by construction).
- Order change from coordinator: measurement harness (scripts/music_eval/) first; no full sweep until
  exp_output/music_eval/report.md exists. Doing node + tests + guides + smoke run only.
- Snapshot of HEAD scripts/music_symbolic (+ umka_v2 drafts, lyrics) in symbolic_head/ (git archive of HEAD
  commit in symbolic_head/HEAD_COMMIT) because the working tree is being edited by another agent.
- Keys: vocal median was A4 (69) in both songs. RU: transpose -12 (Am -> Am, range G3-C5, median E4).
  EN: -10 and -9 and -11 break the accompaniment rule (piano above melody in 4 notes); -8 passes
  (Bb -> D major, range D4-D5, median F#4). Using EN -8.
## node
- Wrote comfyui/custom_nodes/ace_cover_control/{__init__.py,cover_core.py} (mirrored to ~/w/ComfyUI/custom_nodes/),
  tests/ace_cover/test_cover_core.py: 26 pass (model-free, stub DM + stubbed comfy modules).
- Review (exp_output/ace_cover/review/review-node.md): 0 high; fixed order mask (arange), driver reads SaveAudio filename from history, unique tags + staged names, timbre_crop=full, noise_start_step tie parity, empty-ref error, /prompt error body; heun mid-step limitation documented; chunk-mask 1.0 vs 2.0 left open. Tests now 31 (repro_forward_reaches_patch folded in as a test).
- Guides rendered: guides/umka_{en,ru}_s5_{a_synth,b_chiaki,c_melody}.flac + _guide.json (EN D major median F#4, first note 13.4 s; RU A minor median E4, first note 29.1 s = the draft's 8-bar intro). ~94-96 s.
- Smoke takes (seed 1): RU a stock/node1.0/node0.5, b node1.0/stock, c node1.0; EN a stock/node1.0/node0.5, b node1.0/stock, c node1.0. All run (6 s each). Journal confirms per-step flags: strength 0.5 -> 4 cover + 4 non-cover steps, 1.0 -> 8 cover.
- Mixture pyin probe is useless (locks onto piano bass; even the CHiAKi guide scores 0.44): need vocal separation. audio-separator env (scripts/music_eval/uvrun.sh) still installing (uv contention with other agents).
- **Root-cause bug found and fixed (node takes had no vocal line).** First node smoke: voiced 0.6-3 % on the separated vocal, even with timbre = full guide (i.e. same inputs as stock, which sang fine). Cause: ComfyUI's FSQ.codes_to_indices sums code*basis in the model dtype; in bf16 the index (up to 63999) is not exact, so tokenize -> indices -> get_output_from_indices decodes wrong codes. Node now uses the quantized vectors (as stock and upstream do). Regression test added (32 tests). Bad takes kept in audio/superseded_bf16_indices/ (+ takes/superseded_bf16_indices/).
- **After fix, seed 1, pyin on separated vocal vs score (smoke probe, not the harness):** EN node a_synth 0.64 within 50 c, b_chiaki 0.66, cs0.5 0.55, timbre=s115 ref 0.60; stock a_synth 0.65, stock b_chiaki 0.75; plain ACE reference 0.056 (floor). RU: b_chiaki node 0.63, stock 0.66; a_synth guides fail for RU (voiced 18-20 %, median +500 c), c_melody weak in both songs. Plain RU ACE reference 0.029.
- **Coordinator: weak start.** Guides v2 (render_guides_v2.py): intro trimmed to 1 bar + pickup (first note EN 6.0 s, RU 6.9 s), outro 2 bars, steady accompaniment (bass on 1 and 3, 8th-note arpeggio, pad). a_steady / b_steady / c_trim + shifted score MIDI guides/umka_*_s5_v2_score.mid. v1 guides kept as the control cell. Guide sanity: c_trim 1.00, separated b_steady vocal 0.96 (EN) / 0.94 (RU) vs the v2 score.
- **v2 smoke (node, strength 1, timbre none, seeds 1-2):** b_steady first vocal at 10.2-10.6 s (EN) and 6.9-7.3 s (RU) vs 39.8 / 45.3 s for the plain ACE references; first 20 s -0.7..-5.7 dB vs median (references -7.8/-7.9). Melody: EN b_steady 0.74 / 0.49, a_steady 0.73 / (s2 barely sings); RU b_steady 0.16 / 0.21 (worse than v1 b_chiaki 0.63 on one seed: needs the sweep).
- **Blocked:** exp_output/music_eval/report.md does not exist yet, so per the coordinator no sweep. Stopped my ComfyUI (port 8201). Interim report.md written.
