## Music generation (ComfyUI onboarding playground)

**Status:** surveyed 2026-07-16, delta 2026-12-06; first shard runs and a
pipeline redesign 2026-12-20.
**Current belief (2026-12-21):** **ACE-Step 1.5 makes the final audio; our score pipeline steers it** (duration rule from the lyrics, style tags, and cover mode with a melody guide rendered from our score via our `ace_cover_control` node). Takes are judged by the validated harness `scripts/music_eval/`. Lyrics v3/v3b were rewritten from scratch (no people). Read `2026-12-21-ace-steered-pipeline.md` first; the paragraph below is the superseded 2026-12-20 belief.
**Inside the generator (2026-12-24):** `docs/number-guide/`: `README.md` (front page; one chapter per stage: score, singer, mix, latent, codes, words, generator, judges, learning), `findings.md` (what we can use), `claims.md` (how sure we are), `parameters.md` (every
setting). Seven of ACE's 384 cross-attention heads carry the words: switched off, no word is left and the tune stays (Russian jazz, 8 seeds). Covers are now exactly repeatable (`--jitter off`).
ComfyUI rounds the guide to other codes than ACE's authors; the correct way helps the tune of two jazz songs a little, hurts the blues, and our weak buzz measure rises in all three, so the recipe stays (`2026-12-24-comfyui-code-rounding.md`). **Reopened 2026-12-25:** over six more songs the authors' rounding keeps 7 points more notes in every one, and it explains DEMON's lead; waits for a blind listen.

**What is left (2026-12-24):** `2026-12-24-what-is-left.md`. Suggested first: one real jingle by hand, then the one-command pipeline.

**First jingle (2026-12-25):** 15 s, by hand, waiting for the ear; words are weaker than in full songs, about 2 of 8 takes usable. `2026-12-25-first-jingle.md`.

**Listening by many people (idea, 2026-12-24):** one listen is not reliable; the playground should collect blind answers by itself. `2026-12-24-listeners-through-the-playground.md`.

**New words where covers lose them (2026-12-24):** same music, 8 seeds: blues 0.906 to 0.975 words heard by sound (adopted, waiting for the ear); English adopted: Kirill hears "Umka", though the recogniser cannot write it; the voice is "a bit synthetic". Word rules in the recipe; take ranking `scripts/music_eval/rank.py`. `2026-12-24-rewrite-lost-words.md`.

**Measures repaired (2026-12-24, test bench 1.5):** the tune gate counts notes (at least 75 % right) instead of frames, the pitch reading has no random noise, words that only look lost are listed; the build warns about long, sparse lines; new guides have full length (`2026-12-24-measure-repair.md`).
Most lost words are the same words in every take, and the guide's own clarity does not predict the cover's; long sparse lines lose words (rule: at most 11 s per line, at least 1 note per second). See `findings.md`.
**Previous belief (2026-12-20):** for *making songs* we are moving off the
generate → separate → voice-convert → remix pipeline to a **studio-style
pipeline driven by a symbolic song spec**. The spec is MusicXML plus a JSON
sidecar: tempo map, key, chords, melody with one lyric syllable per note,
voice parameters. From it, the piano is rendered with sfizz + Salamander and
a dry guide vocal is sung by OpenUtau + DiffSinger CHiAKi (RU+EN). RVC,
patched, acts as the session singer. Mel stays inside the synthesizer. Cheap
deterministic checks (validator, RU/EN prosody, onset agreement, lyric
coverage, intonation, loudness) replace sampling-time losses. ACE-Step stays
the onboarding exercise and the fallback backing/demo source. Read
`2026-12-20-music-studio-pipeline-design-v2.md` first.
**Onboarding belief (unchanged):** **ACE-Step 1.5 turbo** is the pick — MIT license,
active repo, native in ComfyUI core since v0.12.0 (Feb 2026), and
generates a full 4-minute song in **<10 s on an RTX 3090** (our shard
class). Audio runs through the same LATENT + KSampler machinery as our
image pipelines (denoise dial = audio-to-audio, like img2img), which is
why this thread exists: it's the onboarding exercise for a new
photobooth dev — fast feedback, low stakes, same mental model.

**2026-12-06 delta:** still ACE-Step 1.5 turbo AIO; ComfyUI still marks it
"(Recommended)" and nothing changed in its file/template/node IDs. Two new
song models went native in core: **MiniMax Music 3** (v0.33.0, community
license with attribution) and **YuE2-3B** (v0.36.0, CC BY-NC weights, writes an
editable ABC score first; tops its own benchmark). Both are much slower than
ACE turbo, so they're the "what's next" section of the guide, not the core
exercise. No LeVo 3, no new Stable Audio; Khala renamed Shao.

**Community check (2026-12-06):** hands-on users rate YuE2 ≈ MiniMax
Music 3 above ACE-Step on sound (low confidence, Reddit unreachable), but
ACE-Step is the only one with seconds-per-try speed, a clean ComfyUI bug
record and a permissive license. Decision: **no pivot**; the onboarding
guide was rewritten in place on ACE-Step with a model-choice table and an
optional YuE2 score-editing exercise.

**ACE Music V1 Flash (2026-12-19):** new open model, native in core
v0.49.0 (12-15), self-reported top open SongBench, commercial-use licence
with a $500k notice threshold. Not adopted as the core exercise: in
ComfyUI it takes tens of seconds to minutes per song, it can't run the
audio-to-audio denoise exercise, and it is a week old with open bugs. It
replaces YuE2 as the guide's optional score-editing exercise. Nerdy
Rodent's pipeline added two lessons: a **core LLM prompt helper**
(`TextGenerateV2` + Gemma 4 E4B: image → lyrics/caption, now an exercise
in the guide) and the plan-seed vs render-seed split. Post-production
(stems, Seed-VC/RVC voice conversion, mixing) is custom nodes only, so the
guide mentions it but has no exercise for it.

**Post-production packs reviewed (2026-12-20, static only):** NexusTools'
voice changer is CosyVoice3 (30 s cap), not Seed-VC; MusicTools and
TTS-Audio-Suite's RVC fail *open* (errors return the input audio);
everything is batch-1 and drops to mono at conversion; most model
downloads are unpinned. Proposed first pipeline: kijai Mel-Band RoFormer →
MusicTools DSP → RVC (TTS-Audio-Suite, installed with a constraints file,
not Manager) → recombine. **First run (2026-12-20, 3090 shard):** the whole
chain takes 25–32 s for a 2-minute song. RVC first failed silently: its
requirements.txt omits librosa and others, which install.py adds. The
pack's RMVPE download was too slow and was replaced by a pinned `hf
download`. EN and RU lyrics both come through (Whisper check).

**Redesign (2026-12-20).** Six code+paper reviews: ACE-Step 1.5, RVC,
RoFormer separation, conditioned vocals, symbolic models, music theory.
Findings:
- TTS-Audio-Suite's RVC has four silent train/inference bugs: f0 bins
  1600 vs 1100 Hz, ContentVec layer 11 vs 12, index k=1 vs 8, forced peak
  normalisation. It also has ten fail-open paths.
- ACE-Step skips lyrics because the planner must emit exactly
  `duration×5` codes, and ComfyUI's planner CFG never strengthens the lyrics.
- ACE's lego, repaint and timbre paths exist but are unreachable from stock
  nodes. Lego is unreliable even upstream.
- No open model reliably sings over a given backing.
- Only an LLM or a person can put EN/RU syllables on notes, so an LLM drafts
  the spec under a validator gate.
- Pianist Transformer's tempo-map export lets the piano and the singer share
  one rubato.
- A Wyschnegradsky quarter-tone branch is feasible at about a day.

**A/B round 1 (2026-12-20).** Cleaning the vocal before RVC did not help:
neutral for EN, worse for RU. No RVC setting clearly won. The bug fixes
raise 2–6 kHz energy by 2.5–3 dB in every arm; whether that is "more
accurate" or "harsher" awaits Kirill's blind listening test. Our old click
detector counted onsets after silence as clicks; use `gated_clicks.py`.
A code review then found that **no voice index loaded in any RVC run**,
the first shard runs included. `index_rate` had no effect and the k=8 fix
never ran. Load the index explicitly and fail when it is missing (backlog
in the A/B doc).

**Song-spec scorer (2026-12-20).** Design in
`2026-12-20-song-spec-scorer-design.md`. It has hard gates and grouped
soft scores, and picks best-of-N lexicographically within tolerance bands.
Calibration uses corruption controls. Ideas taken from the YuE2 report:
- the agreement metrics of its Appendix D.1;
- the mismatched-control test;
- best-of-N selection with tolerance bands, after A.3;
- one metric held out of selection;
- features from its expert analysis: motif development, chorus recall,
  bass motion, monotony.

The scorer is used to compare my drafts with YuE2's.

**Drafting comparison (2026-12-20):** `2026-12-20-song-spec-drafting-comparison.md`.
- All 6 author drafts (lead sheets formatted by `scripts/music_spec/compose.py`) pass the gates.
  YuE2 passes 4 of 6 at N=3 and 22 of 32 at N=16. Russian is YuE2's weak point: 9 of 16 RU
  drafts have the wrong note count for the syllables (G1).
- The author drafts score higher on text (0.98 vs 0.88), harmony (0.95 vs 0.78) and melody (0.91 vs 0.83),
  after the code-review fixes (one high bug: downbeats after bar 1 were mis-weighted; winners unchanged).
  That is not yet evidence of better music: I wrote scorer and drafts, and the held-out
  `key_drift` does not favour them. A listening check of the previews decides.
- YuE2 best-of-16 costs ~1 minute locally and is the cheap way to get a passing RU draft.
- Kimi K3.1 Pro added as a third drafter (blind, read-only, one call, ~18 min): 6/6 pass at the
  first attempt. The most balanced by the scorer (text 0.93, melody 0.91, rhythm 0.83, harmony
  0.89) and the most key-stable (held-out 0.91). LLM lead sheets: 12/12 valid vs YuE2 22/32.
- Two reviews of the scorer (Claude subagent, Kimi) each found the high downbeat bug; together
  ~25 distinct issues, fixed. Comparison: `exp_output/song_spec/review/reviewer-comparison.md`.

Runner-ups: Tencent LeVo 2 sounds best but is non-commercial-licensed
and its repo/HF access was flaky at survey time; Stable Audio 3 Small
is the zero-GPU instrumental/SFX fallback (native day-0 in core).
Dead/superseded: YuE, DiffRhythm, MusicGen, ACE v1 wrapper packs.

### Read-first

- **Before briefing any ACE cover run:** [`docs/guides/ace-cover-production-recipe.md`](../../guides/ace-cover-production-recipe.md)
  — the current production settings in one table (register floor E4 / tessitura 67, swing in the guide, K=2 and K=3
  seed-matched until the K=3 listening, 8 ranked seeds, cs 1.0, acute, dry genre caption, Awata guides). Update it in
  the same commit as any dated doc that changes a setting.

- [`2026-07-16-oss-music-generation-comfyui.md`](../2026-07-16-oss-music-generation-comfyui.md)
  — the full survey: 2026 model landscape (ACE-Step 1.5, LeVo 2,
  HeartMuLa, Khala, Muse, Stable Audio 3), licenses, ComfyUI native
  support matrix, core audio nodes, official templates, custom-node
  pack liveness, 3090 fit. **Start here.**
- [`2026-12-06-music-gen-comfyui-update.md`](../2026-12-06-music-gen-comfyui-update.md)
  — delta: MiniMax Music 3 and YuE2 native in core, frontend menu changes,
  App Mode, real ACE template contents. Sources archived in
  `sources/2026-12-06-music-gen/`.
- [`2026-12-06-music-gen-community-reception.md`](../2026-12-06-music-gen-community-reception.md)
  — community sentiment on YuE2 / MiniMax Music 3 vs ACE-Step, and the
  no-pivot decision. Sources in `sources/2026-12-06-music-gen-community/`.
- [`2026-12-19-ace-music-flash-nerdy-rodent-comparison.md`](../2026-12-19-ace-music-flash-nerdy-rodent-comparison.md)
  — ACE Music V1 Flash, Nerdy Rodent's 2026-12-18 pipeline, what the guide
  missed. Transcript in the private hub repo; cards in
  `sources/2026-12-19-ace-music-flash/`.
- [`2026-12-20-music-post-production-node-review.md`](../2026-12-20-music-post-production-node-review.md)
  — static review of the five post-production node packs (separation,
  DSP, RVC, Seed-VC), pipeline-building patterns, ranked upgrades. Pins
  and per-pack reviews in `sources/2026-12-20-music-post-nodes/`.

- [`2026-12-20-music-pipeline-shard-run.md`](../2026-12-20-music-pipeline-shard-run.md)
  — first real run of the post-production chain on the 3090 shard
  (setup, what broke, timings, Whisper check). Click counts corrected in a
  header note.
- [`2026-12-20-music-postprocessing-approach.md`](../2026-12-20-music-postprocessing-approach.md)
  — artifact sources, DSP post-processing v1 measured (fixed loudness, not
  crackle), ranked recommendation. Sources in
  `sources/2026-12-20-music-postprocessing/`.
- [`2026-12-20-music-studio-pipeline-design-v2.md`](../2026-12-20-music-studio-pipeline-design-v2.md)
  — **current direction. Start here for song-making.** Decision record
  (symbolic spec, mel stays in the synthesizer), song spec schema, top and
  fallback per stage, parameter table per stage, checks against the spec,
  theory layer, microtonal branch, plan. Supersedes
  `2026-12-20-music-studio-pipeline-design.md` (v1, kept for the record).
  Reports and archives:
  `sources/2026-12-20-music-pipeline-arch/` (ACE-Step, RVC, separation),
  `sources/2026-12-20-conditioned-vocal/`,
  `sources/2026-12-20-symbolic-music/`,
  `sources/2026-12-20-music-theory/`.
- [`2026-12-20-rvc-ab-round-1.md`](../2026-12-20-rvc-ab-round-1.md)
  — cleaned vs original vocal × RVC settings × the `RVC_FIXES` patch, on
  the shard. Results, the click-metric flaw, process lessons, and the
  blind-listening procedure.

### Next steps

- Pull `ace_step_1.5_turbo_aio.safetensors` onto the shard, load the
  official `audio_ace_step_1_5_checkpoint` template, generate first
  song via the REST API (same driver pattern as
  `scripts/photobooth_sweep/driver.py`).
- Fold into the new-dev onboarding guide as the hands-on ComfyUI
  exercise — done 2026-07-16, rewritten 2026-12-06:
  `docs/onboarding/comfyui-basics-music.md`.
- Time ACE-Step, ACE Music Flash (needs ≥ v0.49) and YuE2 in native
  ComfyUI on the 3090 shard (no ComfyUI numbers exist for that card).
- Studio-style pipeline: plan in the v2 design doc. In order:
  1. Kirill's blind listening test of A/B round 1.
  2. A 1-hour CPU spike of lyric import plus the shared tempo map
     (Claude MusicXML → music21 → Pianist Transformer → OpenUtau).
  3. A one-verse RU spike through the whole new chain.
  4. Validator and prosody checker, then the auto-voicer.
  5. A 1-hour ACE lego lottery.
  6. The microtonal branch.
- Song spec ownership: answered 2026-12-20, both Claude and YuE2 draft and the
  scorer judges. Done: scorer, both draft pools, comparison. Left: a listening
  check of `exp_output/song_spec/preview/`, and rendering both winners through
  `YuE2GenerateMusic` as a fixed ABC prefix.
- Music theory basics and grading for a non-musician (2026-12-20):
  `2026-12-20-music-theory-basics.md` — notation, tonic, cadences, phrases, melodic forces; the
  report-card complaints map to missing cadences, short phrase-final notes and no braking; plan: phrase
  checker calibrated on real melodies, SongEval/SongBench on renders, pairwise listening with anchors.
  Sources `sources/2026-12-20-music-theory-basics/` (+ notes-*.md), `sources/2026-12-20-song-grading/`.
  Results (same doc): a phrase checker calibrated on 8,240 folk songs + 364 chorales separates real songs
  from drafts but does not predict Kirill's ratings (n=8); every draft has far more short notes than real
  songs; SongEval on renders agrees on the top pool only. New default sung preview; re-listen pack pending.
- Prior art (2026-12-20): `2026-12-20-melody-grading-prior-art.md` — most of the hand-built checker exists
  (melody-features, AMADS, IDyOM, LBDM, POP909 phrase labels, ReLyMe lyric-fit scorer); our scorer penalises
  repetition, which the literature says lines need; LBDM spike: the two favourite drafts are the only ones
  whose strongest melodic breaks fall at line ends. Plan there supersedes the theory doc's next steps.
- Composing handbook (2026-12-20): `2026-12-20-composing-process-handbook.md` — staged drafting replaces
  one-pass note-by-note LLM drafting: plan → harmony planned from cadences → skeleton → word rhythm →
  surface, each stage checked by `scripts/music_spec/staged.py` with repair rounds (`staged_run.py`, Kimi).
  Rules live in a `Style` profile (microtones out of scope, pitch is 12-tone MIDI end to end). Since the
  2026-12-21 style slice a profile is data (modes, chord menu, kinds, harmonic rhythm, voice leading, form
  templates, feel, texture) and five exist: common_practice, electro_swing, blues, jazz_standard,
  modal_soul_jazz; each has a handbook section (*Modal soul-jazz* lists its source gap).
- TeleMelody spike (2026-12-20): runs on CPU in ~2 s, but scores below every rated draft in EN and RU;
  kept as a baseline row only (prior-art doc, *TeleMelody spike*).
- End-to-end (2026-12-20): YuE2 sings a fixed spec plan with sung_right 0.41–0.80 against a
  wrong-spec control of 0.09–0.26; author drafts best-take ~0.80 vs YuE2's own ~0.68; seed choice
  matters (0.41 vs 0.71). Drafting-comparison doc, *End-to-end renders and spec adherence*.
- Todo list for studio steps and model directions (ACE coverage score, planner CFG fix, timbre
  token, lego/repaint node; own ComfyUI nodes are fine): v2 design doc, section *Todo: studio steps
  and model directions not yet built*.
- Post-production pipeline: done 2026-12-20 (see the shard-run doc). Left:
  a listening test, an RVC fail-open assertion in the driver, the ACE Music
  Flash variant, and Seed-VC.

### Cross-thread

- [[reference-comfyui-shard-runbook]] — the Windows 3090 host this
  would run on
- `_topics/photobooth-sweep.md` — the pipeline the onboarding leads to

## Research map (2026-12-20)

Every research thread, its report, what it decided, and where its follow-ups live. Reports are under
`docs/research/sources/<archive>/` with their saved sources.

- **Model landscape and community** (`2026-12-06-music-gen`, `-community`; docs `2026-12-06-music-gen-comfyui-update.md`,
  `-community-reception.md`, `2026-12-19-ace-music-flash-nerdy-rodent-comparison.md`): ACE-Step 1.5 stays the
  core; YuE2 for symbolic drafting. Follow-ups: the docs' *Open items*.
- **Architecture, paper vs code: ACE-Step, RVC, separation** (`2026-12-20-music-pipeline-arch/report-ace-step.md`,
  `report-rvc.md`, `report-separation.md`; docs `2026-12-20-music-studio-pipeline-design.md`, `-v2.md`,
  `2026-12-20-rvc-ab-round-1.md`):
  - *Losses*: sampling-time losses (DPS / universal guidance through the VAE) were weighed and rejected:
    turbo is an 8-step distilled student where gradient guidance is unreliable, the skipped chorus is decided by
    the codes context that gradients on x do not rewrite, and each guided step costs 4–6×. Replaced by
    deterministic per-stage checks, AAS reranking, and a reward LoRA (DiffusionNTF/DPO with AAS + Whisper) as
    the last resort. A differentiable soft-coverage on the AAS heads is the one latent-space loss still open.
  - *Heads, ranked*: AAS scorer; timbre reference then an optimised 2048-d timbre token; lego/repaint node;
    DiT LoRA; learned coverage head (only if raw AAS disagrees with Whisper); latent artifact classifier (low value).
  - *Reverse variant*: guide melody → cover codes → `complete` builds the accompaniment.
  - Follow-ups: v2 design *Todo*, model directions 1–6. Not yet listed there: the learned coverage head, the
    soft-coverage guidance term, the reverse variant.
- **Conditioned vocal, the studio way** (`2026-12-20-conditioned-vocal/report.md`): no open model reliably
  sings a dry vocal over our backing (ACE lego ~1 take in 10 usable on dense mixes); the symbolic spine works:
  one song file → sfizz piano + OpenUtau/DiffSinger CHiAKi guide vocal (RU/EN, commercial, RVC allowed) → RVC.
  SoulX-Singer is the EN zero-shot fallback. Follow-ups: v2 design *Plan* (lyric-import spike).
- **Symbolic models, score consumers, representation** (`2026-12-20-symbolic-music/report.md`): no open model
  writes Russian lyrics onto notes; MIDI infilling exists (Anticipatory Music Transformer, MIDI-LLM, Moonbeam);
  Pianist Transformer gives rubato as an editable tempo map shared with the vocal; neural pianos lose timing;
  mel stays inside the synthesiser. **Microtones are possible on the symbolic route**: DiffSinger reads
  fractional MIDI pitch and OpenUtau carries it via `PITD`; it is ACE-Step and YuE2 that are 12-tone.
  Follow-ups: v2 design *Plan*. Not yet listed: AMT accompaniment infill, deterministic Chopin left-hand voicing
  from the chord track, VirtuosoNet as a performance fallback, the microtone route.
- **Scorer ideas from the YuE2 paper** (`2026-12-20-song-spec-scorer`; doc `2026-12-20-song-spec-scorer-design.md`):
  Appendix D.1 agreement metrics → `compare.py`; grammar-free ABC sampling → our gates.
- **Theory, grading and prior art** (`2026-12-20-music-theory`, `-music-theory-basics`, `-song-grading`,
  `-melody-eval-prior-art`, `-lyric-melody-prior-art`, `-telemelody-spike`; docs `2026-12-20-music-theory-basics.md`,
  `-melody-grading-prior-art.md`, `-composing-process-handbook.md`): the staged drafting and its checks; the
  grading plan in the prior-art doc's *Plan*; TeleMelody kept as a baseline.
- **Post-production** (`2026-12-20-music-postprocessing`, `-music-post-nodes`; docs `2026-12-20-music-postprocessing-approach.md`,
  `-music-post-production-node-review.md`, `-music-pipeline-shard-run.md`): upstream repair barely helps; the
  symbolic spine avoids the damage instead. Follow-ups: RVC A/B round 1 listening.

## Open work (2026-12-21)

**K=3 as the cover production cell (2026-12-21)** (`2026-12-21-ace-k3-production.md`, archive `exp_output/ace_k3_production/`): both v3b songs (RU c1f pexp60fixvib, EN r1f pexp100vib), cs 1.0, capA_dry, 8 seeds, rule pre-registered (5e595669). K=3 wins every melody/word measure (note hits RU 0.921→0.984, EN 0.922→0.986, never worse on a seed; RU recall 0.868→0.927, skipped 16→4) but the rule keeps **K=2** on narrow single-seed failures (RU clicks guard 2 vs 0 takes; EN skipped 5 vs 4, one seed mishearing the hook). Accompaniment copying is up in both songs (acc_sim +0.017 RU 8/8, +0.011 EN 7/8). Buzz is not K=3-specific: K=2 fails it too (13/16); K=3 adds +0.3-0.4 dB, about the f0 jitter, from a darker, less breathy high band; guides and plain ACE read lower. Production default unchanged; blind A/B `finals/mp3_k3_ab/` (8 trials, keep / voice / piano) decides.

**Frameworks comparison (2026-12-21)** (`2026-12-21-music-frameworks-comparison.md`, probes `exp_output/music_frameworks/`): every fundamental the audit lists is modelled elsewhere; music21 (BSD-3, active) passes 28/29 of the audit's failing cases (applied chords, aug6, N6, Picardy, F dorian, 5/4 as 3+2, 7/8 as 2+2+3, triplets, pickups); its Roman-numeral labeller is chord-local (over-labels V/x, spelling-sensitive key finder), so a small context layer is ours. Costs: import 1.25 s, 0.1-0.4 s per draft. Belief: use music21 for all theory and I/O; algebra (intervals in Z³, modes as translated windows on the line of fifths, meters as partitions) as the design and test language, not a second core. The audit's 15 slices collapse to 4 by mechanism (~12 d) plus acceptance (~3 d). We missed it because the v2 design's 'use music21' was hand-rolled in the build; fix: a reference-model step before writing any theory rule.

**Composer fundamentals audit (2026-12-21)** (`2026-12-21-composer-fundamentals-audit.md`, probes `exp_output/composer_fundamentals/`): notation is ahead of theory. Chromatic chords parse and voice, but function is read from the root only; G3 in-key share fails chromatic and modal melodies; aug6 flagged wrongly, Picardy scores 0, held tonic breaks cadences; no modes; pushes only in electro_swing; no triplets, pickups or dense 16ths; blues AAB blocked; renderer 4/4 only with two textures; ACE time signature fixed at 4. Master table ranks 20 fundamentals by styles needing them; 15 slices (~33 d) end with blues, jazz_standard, then the modal soul-jazz Umka song.

**Listener feedback (2026-12-21):** Russian MP3 set for outside graders in `exp_output/music_symbolic/finals/mp3_ru/` (README in Russian, EN version in `mp3/README.txt`); first verdict in `mp3_ru/feedback.md`: a piano player liked `umka_v3b_ru_cover` (our melody) and `umka_v3_ru_plain` (ACE's own).

**Guide voice humanising (2026-12-21)** (`2026-12-21-guide-voice-humanising.md`): the flat guide pitch line is our harness's — the headless OpenUtau renderer never loads Awata's DiffSinger pitch model. Guide 1.4 cents in-note movement / 0% vibrato, ACE plain 13-17 / ~40%, K=2 cover 4.4 / 16%. Plan: P1 load rendered pitch (pexp), P2 vibrato, P3 SVC into ACE's own voice (SoulX-Singer-SVC), P4 Oktyabrina for RU.

**ACE LoRAs (2026-12-21)** (`2026-12-21-ace-lora-survey.md`): no ready natural-voice LoRA for 1.5; ComfyUI loads 1.5 LoRAs (alpha half-strength gotcha); Side-Step is the trainer to use. Not first for the synthetic-voice problem; optional VocalSet-adapter probe; if needed, a self-distilled LoRA from our best plain ACE takes (<1 h on the 5090).

**RU main song on G4 (2026-12-21)** (`2026-12-21-ace-ru-main-g4-guide.md`, archive `exp_output/ace_ru_g4/`): K=2 on G4 gives kappa 0.81, recall 0.80, ringing 10.95, 3 takes passing every validated gate (E4: 2); costs: opening words lost in 3 of 8 seeds, buzz fails 7 of 8 (as EN on G4). Main song G4 / alt E4 can serve both languages if the buzz is inaudible. G4 voice is further from the guide voice (48 vs 40).

**Synthetic voice in noised-start covers (2026-12-21)** (`2026-12-21-synthetic-voice-in-covers.md`): listeners hear K=2 covers as "synthetic"; not reverb or ringing by measurement; it follows closeness to the guide voice. Cause: the noised start bypasses the cover node's melody/voice split and carries the guide singer's timbre and flat pitch line. Rule: the guide passes only notes, rhythm, word timing. Ranked ideas there; research on ACE LoRAs and guide-voice humanising running.

**English covers with the same fix (2026-12-21)** (`2026-12-21-ace-en-cover-noised-start.md`, archive `exp_output/ace_en_cover/`): K=2 lifts EN kappa to 0.82–0.86 (main) and 0.85 (alt), recall 0.95. The main song still rings on E4 (13.6–14.0 dB, the voice's height, not the method); on the G4 guide with K=2 it passes (ringing 9.8, no lost opening). Settings: K=2, cs 1.0, capA_dry, 8 seeds; main EN on G4, alt EN on E4. Open: RU main on G4 with K=2; buzz; start level; listening.

**DiffSinger voicebank architecture (2026-12-21)** (`2026-12-21-diffsinger-voicebank-architecture.md`, archive `exp_output/diffsinger_arch/`): five ONNX networks (linguistic, duration, pitch, optional variance, acoustic) + NSF-HiFiGAN vocoder; the acoustic adds every condition (pitch, curves, speaker) into one 384-d frame vector, then ConvNeXt aux mel + rectified-flow refine (LYNXNet or WaveNet). Speaker embeds and weights are private per bank (cross-bank cosine ≈ 0, no shared base) → no StyleGAN-style cross-bank mixing; vocoders are interchangeable (same mel spec). Travel within a bank is gradual; extrapolation saturates (~1.1x at 2x). No LoRA anywhere; no bank ships a ckpt (only the CHiAKi vocoder, Apache-2.0). CHiAKi's ONNX carries hand-made graph surgery. Ranked: CHiAKi vocoder on Awata, CHiAKi variance curves, Awata colour mixes, SVC (P3), own licensed bank last.

**Electro-swing acceptance run (2026-12-21)** (`2026-12-21-electro-swing-acceptance.md`, archive `exp_output/electro_swing/acceptance/`, MP3s `finals/mp3_electro_swing/`). ACE does not swing from the caption and copies a cover guide's timing, so the swing is written into the guide at score level (1.5). K=3 holds this 122 bpm melody (note hits 0.86-0.93) where K=2 loses notes. The vocal is not pulled toward the guide voice; the accompaniment copies more at K=3. Pushes survive ACE: the pushed takes land 58-88 % at the push onset, their seed-matched no-push twins 12-25 %. Whether pushes sound better waits on 8 blind pairs. Kappa ceiling: the guide itself reads 0.52/0.56 (chance 0.50), so note hits are the melody measure. RU guide voice pexp60fixvib is confirmed by listening.

**Russian guide singers (2026-12-21)** (`2026-12-21-guide-singers-ru.md`, archive `exp_output/guide_singers_ru/`): OpenUtau already runs a bank's variance model on every render and adds our `curves` as offsets, so no harness change. No RU vowel-typing mismatch for Oktyabrina or CHiAKi. pexp 60 for both (higher pexp moves notes). Oktyabrina pexp60 + vibrato + tension -20 / voicing 85 passes every guide gate and harness check (GigaAM 0.931, Whisper 0.951, kappa 0.755): first RU guide to do so; ACE takes next (private only, author permission needed). CHiAKi keeps notes (0.99-1.00) but skips a line, recall 0.84, buzz over gate: no takes as is. **ACE takes** (`exp_output/guide_singers_ru/ace/`): K=3 beats K=2 for every guide; Oktyabrina A at K=3 is the best RU cell by the measures (hits 0.984, recall 0.927, skipped 2,0,1,0, ring 9.8 vs Awata K=3 0.984 / 0.917 / 1,1,1,1 / 11.3); Oktyabrina B has the best notes (0.997) but ACE drops the bridge in 7/8 takes (recall 0.809). Blind set B vs Awata (K=3) at `exp_output/music_symbolic/finals/mp3_guide_singers_ru/`; listening open.

**Guide-voice questions in flight (2026-12-21, Kirill)**: (1) Awata cannot get tension/breathiness/voicing/energy — training-time embeds, absent from its acoustic ONNX (`2026-12-21-guide-voice-humanising.md`); installed banks with them: CHiAKi (commercial-clear), Oktyabrina and Daisuke (need permission). RU guide arms with Oktyabrina and CHiAKi: `exp_output/guide_singers_ru/`. (2) Voicebank internals — embeddings, layers, networks, training/LoRA levers, cross-bank "Frankenstein" part swaps (StyleGAN-style mixing), embedding travel / voice morphing: `2026-12-21-diffsinger-voicebank-architecture.md`, `exp_output/diffsinger_arch/`. (3) Remove the middle man — score straight into ACE's conditioning instead of an audio guide: `2026-12-21-ace-direct-conditioning.md`, `exp_output/ace_direct/`. Listening 2026-12-21: vocoder swap and Awata colour travel not distinguishable on one 3 s probe — inconclusive; fair test (full verse, in ACE takes) deferred. (4) Spike, then non-commercial pipeline, then commercial rebuild: `2026-12-21-spike-no-synthetic-voice.md`. Measured (listening open): every noised start without Awata fails the melody gate (carrier start hits 0.853, recall 0.70; self-cover 0.786); carrier codes lose words; the flat line rides the codes (K=0 as flat as K=2); d0+d2-masked LM codes dropped; A0 at K=3 beats K=2 on every measure (`exp_output/spike_no_voice/report.md`). Electro-swing run has the GPU and priority. Backlog: `docs/music-backlog.md`.

**Score straight into ACE (2026-12-21)** (`2026-12-21-ace-direct-conditioning.md`, archive `exp_output/ace_direct/`): conditioning path mapped (VAE 64-d at 25 Hz → attention-pooled 5 Hz FSQ codes, 6 digits, ~16 bit per 200 ms → detokenized hints as the DiT's source; lyrics via Qwen3 embeddings and cross-attention, no alignment input; timbre one token from a 30 s reference). CPU probe: two code digits carry pitch independent of voice but alias at 6 and 12 semitones, matching ACE's K=0 note moves; the synthetic timbre comes in through the noised start's guide latent, not mainly the codes; hints are not latents. Ranked next steps: split the guide (codes from Awata, noised start from a voiceless render), melody-constrained LM codes, score-to-code mapper, f0/phoneme adapter. Voicebank becomes a performance model, not a singer.

**Russian guide pitch — listening (2026-12-21)**: baseline very synthetic, pexp60fix ok-ish, pexp60fixvib decent → **adopted for RU guides**; wants more natural still (RU pexp100 moves notes).

**English guide pitch model (2026-12-21)** (`2026-12-21-guide-pitch-model-en.md`, archive `exp_output/guide_pitch_p1/`): opt-in `load_rendered_pitch` gives guides natural pitch; pexp100 + vibrato is the only EN arm passing every guide gate and its K=2 takes reach ACE's natural motion (13.6 c / 40 %), ringing 12.5 → 10.0 dB, recall unchanged. DTW kappa falls 0.85 → 0.71, mostly the metric (the pitched guide itself scores 0.70); a note-level check drops ~3 points. Copy check moved toward the guide voice. Listening (2026-12-21): baselines all synthetic, pexp100vib_s1 and pexp100_s4 good, pexp60_s3 in between — **adopted for EN guides**; note-level melody gate now needed.

**Russian guide pitch fix (2026-12-21)** (`2026-12-21-guide-pitch-ru-vowel-fix.md`, archive `exp_output/guide_pitch_ru/`): Russian pitch-model guides went wrong because Awata's pitch dictionary types `ru/x`/`ru/y` as non-vowels; opt-in `pitch_vowels` retypes them for the pitch model only (default renders byte-identical). Best RU arm pexp60: 10.7 c in-note, 0.947 notes within 15 c (0.976 on vowel frames), recall 0.90; no arm passes every guide gate. ACE takes anyway (K=2, seeds 1–4): pexp60 + vibrato beats the baseline on recall (0.853 vs 0.784) and skipped lines (7 vs 10), 9.6 c / 34 % vibrato, but note hits 0.938 vs 0.968, kappa 0.70 vs 0.84; blind pairs in `finals/mp3_guide_pitch_ru/`. Open: listening verdict, vowel-frame note gate.

**Russian covers fixed (2026-12-21)** (`2026-12-21-ace-ru-cover-noised-start.md`, archive `exp_output/ace_ru_cover/`): ACE's Russian voice lifts every note below about E4, which was the whole RU-vs-EN gap. Starting the sampler from the noised guide at step 2 of 8 (`run_cover.py --noise-start 2`, upstream cover_noise_strength) gives kappa 0.78 / 0.80 and RU recall 0.83 / 0.76 on the full main / alternative songs. Lyric marks, a Russian timbre reference, captions and the language tag do nothing; screen RU on full songs, not excerpts. Open: listening (guide leakage), alt bridge words, line-final «-ит», English with the same setting.

Backlog of known, not-started work: `docs/music-backlog.md` (jazz profile, Wyschnegradsky quarter-tones, sound, words, measurement).

**ACE-steered finals** (`2026-12-21-ace-steered-pipeline.md`, results `2026-12-21-final-songs-v3-results.md`): four songs on lyrics v3 and v3b built, archive `exp_output/final_v3/`; 0/317 takes pass every gate (start level mostly); EN covers keep our tune, RU covers do not (RU uses plain ACE); ACE holds the voice at F#4–G4. Blind pack `final-v3-2026-12-21` waits for Kirill's ratings. Next for RU covers: RU timbre reference, lengthen mode, 2-bar hooks. Open: Kirill's verdicts on the follow-up takes (dry Russian, drums or not); EN stress control untested; harness gates need more ratings.

## Open work (2026-12-20 night)

**Staged drafting (current thread):**
- Rhythm variety: ru_S1 scores rhythm 0.48 (near-uniform syllable lengths); add it to the rhythm brief, maybe a check.
- Finish the EN draft, then two drafts per language with different character ideas.
- Blind sung pack: staged drafts vs YuE2 favourites (TeleMelody as a baseline row), Kirill rates.
- Handbook *Known gaps*: primed-variant "same start" (M10), chord quality in roles (L1), tendency tones on line
  ends (L6), two chords per bar in 3/4 (L7), EN lyrics lack punctuation (L8), jazz-profile constants (M8).
- Docs: a dated results doc for staged runs, runbook (verification guide, test count), CHANGELOG.

**Grading plan** (`2026-12-20-melody-grading-prior-art.md`, *Plan*): duration-variety reward → within-phrase
motif measure; port ReLyMe's English scorer; melody-features, POP909 recalibration, IDyOM; ROC listening order.

**Final songs (2026-12-20)** (`2026-12-20-final-songs-build-decisions.md`): symbolic route, CHiAKi without RVC,
finals = approved YuE2 drafts ru_s5/en_s5, staged ru_S3/en_S2 as candidates, ACE best-of-16 as reference. Main
open problem: diction (English word recall 0.40–0.46 vs ACE 0.80). Verification: `docs/runbooks/music-final-songs-manual-verification.md`.

**ACE lyric coverage** (`2026-12-20-ace-lyric-coverage.md`): AAS node built and **adopted** for best-of-8
on the ACE route (Spearman 0.70–0.86 vs Whisper; the pick always beats the group mean).

**Second grader** (`2026-12-20-relyme-second-grader.md`): ReLyMe ported and **not adopted** (no relation to
Kirill's ratings, conflicts with our stress rules); its rest-inside-a-word rule moved into `phrase_check.py`.

**Symbolic route** (`2026-12-20-lyric-import-spike.md`): lyric-import spike **go, with changes** — syllables
exact, OpenUtau follows the tempo map by MIDI, piano and vocal in sync; needs tempo by MIDI, Pianist Transformer
map rescaled, stress overrides, piano offset. **Production build done** (`2026-12-20-symbolic-production-build.md`,
report `exp_output/music_symbolic/report.md`): `scripts/music_symbolic/` renders ru_s5/en_s5 finals and ru_S3/en_S2
alternates, all QC pass (−14 LUFS, 0 clicks, syllables on notes, vocal–piano sync 0–6 ms; RU Whisper CER 0.34–0.47).
Next: Kirill listens to `exp_output/music_symbolic/finals/`.

**Production chain** (`2026-12-20-music-studio-pipeline-design-v2.md`, *Todo*): lyric-import spike (OpenUtau,
Pianist Transformer, sfizz); ACE AAS rerank, planner CFG fix, timbre reference node, lego/repaint node, YuE2
melody mode, reward LoRA last; studio steps (key for the singer, whole-song lyrics with stress, lyric craft,
producer notes, vocal editing, mastering, timed syllables at render).

**Research follow-ups not yet in any todo** (from the map above): learned coverage head and soft-coverage
guidance term (ACE); reverse variant (guide → cover codes → complete); AMT accompaniment infill; deterministic
Chopin left-hand voicing; VirtuosoNet fallback; the microtone route (DiffSinger fractional pitch / OpenUtau
`PITD`), which is how quarter-tones would be done if a song needs them.

**Waiting on Kirill:** RVC A/B round 1 (`exp_output/music_pipeline_shard/ab1/blind/`); the L06 artifact near
1:20 and the "truncated notes / stumbles" in the sung preview. (Decided 2026-12-20: third-party page copies
are local-only, git-ignored under `docs/research/sources/`; "reviews as subagents" stays out of the global
CLAUDE.md for now.)

**Composer fundamentals score changes (2026-12-21)** (`2026-12-21-composer-fundamentals-score-changes.md`): the ledger of every style-regression snapshot change while the composer fundamentals are built on music21, with one justification line per change and the spec amendments made during planning. The meter and rhythm slice (Tasks 18–27: `meter.Metre`, grouped and odd meters, triplets, pickups, real time signatures through MIDI and ACE) changed no snapshot entry against `f83a9d5e`.

**Umka product brief for lyrics (2026-12-21)** (`2026-12-21-umka-product-brief-for-lyrics.md`): Kirill — every song is about the product (Umka, the museum control system from umka.maugry.ru), never the cartoon. The brief lists the sung images (one tablet, no flash drive, no-internet resilience, see a frozen kiosk from the desk, scenarios started by visitor/guide/sensor, roles) and the rules (no names, no jargon, no company details).

**Adversarial lyrics review (2026-12-21)** (`2026-12-21-adversarial-lyrics-review.md`): Kirill asked for fix rounds with adversarial review of the acceptance lyrics. Protocol: mechanical gate, then two independent readers from different models (Claude + Kimi K3.1 Pro) with a fixed checklist (language, meaning vs product brief, rhyme/form, singability, genre idiom, hook, rules, cringe test), merge, writer answers each finding, fresh readers next round; stop at no Blocker/Major or after two rounds.

**Fundamentals acceptance covers (2026-12-22)** (`2026-12-22-fundamentals-acceptance-covers.md`): blues (shuffle), jazz (swing) and modal soul-jazz drafts sung through the RU guide (Awata pexp60fixvib) and ACE cover, K=2 and K=3, 8 seeds each. Melody and feel hold (K=3 beats K=2 again; blues swing 2.0 kept, jazz 1.39 kept) and the modal song is clean (recall 0.95, 0 skipped lines), but blues and jazz lose most words (recall 0.07 to 0.30, 4 to 6 lines skipped, no take passes). Plain-lyrics and verse-tag arms did not help. Cause open; investigation running separately. Listening pack not built.

**ACE cover input math (2026-12-22)** (`2026-12-22-ace-cover-input-math.md`; probes in `docs/guides/ace-diagnostic-techniques.md`): the guide reaches the DiT twice (codes/hints and the K-noised start latent, 17 % at K=3), and at K≥2 the start latent, not the codes, sets the layout; caption and lyrics share one cross-attention softmax; jazz loses its words to the kit (brushes/ride 16 dB over the voice at 3–8 kHz in every sung window; others have the voice 13–21 dB over), blues to a weak guide performance (vocal-only still 0.49); the jazz band also overwrites the codes' pitch digits in 73 % of sung windows. Curves to try: route voice/band to separate channels (2×2), duck the band per 200 ms window, hint interpolation, lyric attention gain, lyric-only guidance.

**Product idea (2026-12-22)** (`2026-12-22-music-theory-playground-idea.md`): an interactive music-theory playground on the composing pipeline — every stage's choice explained and editable, any intermediary rendered, one-change A/B on a whole song; not designed yet.

- **Genre scan (2026-12-25, `2026-12-25-genre-scan.md`):** one even-eighth tune in six genres by caption only: words 0.86-1.00,
  notes 0.82-0.88; the guide thins the band; genre waits for the ear (CLAP judge is weak).
- **Famous tunes through our chain (2026-12-25, `2026-12-25-known-tunes-result.md`):** tune kept (84-90 % of notes), computer judge cannot tell them from our quick tune, Korobeiniki loses words; waits for the ear. Checking a take (10 s) takes longer than making it (4 s).
- **DEMON analysis (2026-12-25, `2026-12-25-demon-analysis.md`):** runs our generator live; for us first a speed idea (keep the model loaded), then freedom per moment, morph, style directions; over six songs: words as ours, more notes right (94 % against 86 %), more buzz by our number; one blues had said the opposite about the notes. Yardstick only.
- **ACE stays loaded with one ComfyUI setting (2026-12-25, `exp_output/pipeline_runs/2026-12-25-resident-model/README.md`):** 0.9 s a take, identical sound; no program of our own needed. The sung guide (about 111 s) is now the slow part.
- **Compare over many songs (2026-12-25, `docs/guides/music-recordings-table.md`):** one table of all recordings; songs count, not seeds. Verdicts from one song are hints.
- **Playground for listeners (2026-12-25, `docs/superpowers/specs/2026-12-25-playground-answers-design.md`):** saved answers, blind questions, "Something sounds wrong", report by people. Built; try it with `docs/guides/playground-listeners-check.md`. Not yet used by anybody.
- **Interactive orchestra (2026-12-25, `2026-12-25-interactive-orchestra.md`):** three speeds of real time, our step times, live projects (DEMON runs ACE-Step 1.5 live on a 5090 by its authors' numbers), spike plan.
- **Human-led iteration (2026-12-25, `2026-12-25-human-led-iteration.md`):** what a composer iterates on, plain words to causes, first small version of a workshop in the playground; proposal.
- **Composer capability (2026-12-25, `2026-12-25-composer-capability-test.md`):** theory prevents wrong notes but does not plan tension, motif or hook; three-part test proposed.
- **Playground voice (2026-12-25, `2026-12-25-playground-chiaki-voice.md`):** CHiAKi replaced Awata everywhere on the site, credits page added; words in the voice alone are less clear, waits for the ear.
- **Genres in the playground (2026-12-25, `2026-12-25-playground-and-genres.md`):** proposal: a genre question for listeners and one lesson, no redesign.
- **Wider genres (2026-12-25, `2026-12-25-wider-genres.md`):** composer ready, band patterns and listening are per genre;
  bossa, waltz, pop, disco and funk are cheapest. Proposed first: a genre scan with a voice-only guide (untested).
- **Theory gaps and new genres (2026-12-22, `2026-12-22-theory-gaps-and-new-genres.md`):** the theory left is voice
  types, instrumental sections, dynamics, modulation within a section, melody craft and an ACE line-density gate.
  Estimates: trance 2–3 days for a vocal song, metal 3–4 days plus a male range, hip-hop about 1 week plus a
  guide-voice spike. The bottleneck is now the guide voice and ACE acceptance per style, not theory.
- **Long vowels and barks (2026-12-23, `2026-12-23-long-vowels-and-barks.md`):** Kirill rejected all three jazz takes:
  long vowels, barks, a dropout. 69 % of the jazz's sung time is on syllables over 1 s (blues 65 %, modal 0 %). The bark
  checked is a lone loud eighth in our own guide. Songs are rewritten rhythm-first; the guide question is parked.
- **CHiAKi guide retest (2026-12-23, `2026-12-23-chiaki-guide-retest.md`):** the voice whose terms allow paid work gives RU jazz
  covers with words as clear as Awata's, though its own guide is much less clear; note starts are looser. Kirill, 2026-12-24: "I like CHiAKi" → default RU guide voice.
- **All lessons and the design for "Under the hood" (2026-12-25):** eight more lessons (`docs/superpowers/specs/2026-12-25-all-lessons-design.md`); seven designed pages for LLM enthusiasts, the start page and page 1 built, waiting for a try-out (`docs/superpowers/specs/2026-12-25-under-the-hood-design.md`).
- **Missing playground lessons (2026-12-23, `2026-12-23-missing-theory-lessons.md`):** checked against eight theory courses
  and books. The two lessons start in the middle: home note, beat, major/minor and chord come first everywhere else.
- **Words to music (2026-12-25, `2026-12-25-words-to-music-map.md`):** wish words to means, with evidence marks, and what carries each in our score, CHiAKi and ACE; from reading, corrected after a hostile review, no word tested by us. "Darker" has three meanings, "menacing" two opposite ones; ask or test before naming a button.
- **Stockholm dome (2026-12-25, `2026-12-25-dome-conductor.md`):** visitors change only the speed of a recording; answers came 2-4 beats late and felt deaf; hesitant movements were misread.
- **Sampler experiments (2026-12-24, `2026-12-24-ace-sampler-experiments.md`):** Heun and 16 steps bring nothing, chunk mask 2 breaks the generator; keep five Euler steps.
- **Product strategy (2026-12-23, `2026-12-23-product-strategy-playground-to-jingles.md`; parked by Kirill):** playground into jingle writer. Evidence in `2026-12-23-jingle-market.md` (cheap and fast rivals exist; wish for control weakly
  supported) and `2026-12-23-playground-funnel-and-products.md` (no proof that learners become makers; test one hobby player first).
- **Rights check (2026-12-23, `2026-12-23-rights-check-pipeline-output.md`):** songs with the Awata guide are not clear to sell; the voice is the problem, not ACE-Step. CHiAKi became the default since.
- **Playground prior art (2026-12-22, `2026-12-22-theory-playground-prior-art.md`):** scan of interactive theory tools, mostly from vendors' own pages.
