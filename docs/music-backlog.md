---
status: live
topic: music-generation
---

# Music pipeline backlog

Work we know about but have not started. Newest decisions live in `docs/research/_topics/music-generation.md`;
this file is the to-do list. Move an item to the topic index (and a dated doc) when it starts, and delete it here
when it is done.

**Big picture (2026-12-24):** `docs/research/2026-12-24-what-is-left.md`: playground, number guide, pipeline, and a suggested order.

## In progress

- **Priority (Kirill, 2026-12-22): a complete, decent pipeline first, then the theory playground.** "Decent" here,
  as our working bar for Russian songs: every acceptance style (modal, blues, jazz, electro-swing) goes from song
  spec to final MP3 with one command path. Each final keeps the words (median recall ≥ 0.75, no lines lost) and the
  style's feel (swing styles ≥ 1.25 mix swing). Gaps, in order:
  1. Groove without word loss for band styles: combine a voice-guided and a band-guided pass (jazz spike
     `exp_output/fundamentals_acceptance/spike_combine/`, ideas in `2026-12-22-ace-cover-input-math.md`).
  2. Blues words: diagnosed (`spike_blues_words`). The 16 s, sparse lines at 60 bpm are too slow for ACE's lyric
     alignment. Re-drafted at 90 bpm: 0.69, 1 line skipped (`spike_blues_tempo`), short of the bar. Next: a
     denser blues line (more syllables, or a 2-bar vocal phrase plus a 2-bar fill). The composer warns above
     11 s per sung line or below 1.0 notes/s since 2026-12-24.
  3. Jazz: line 5 stress fixed (2026-12-23), then the whole song rejected by ear; rewrite text and rhythm (see below).
  4. Re-make the blues and jazz finals with the adopted recipe and build the listening pack (`scripts/make_pairs.py`).
  5. Record the GPU acceptance tasks 45/48/51 in the ledger and finish the branch.
- **Second GPU for covers: the .25 shard (Kirill, 2026-12-22): ready.** The driver is
  `exp_output/fundamentals_acceptance/scripts/run_cover_remote.py --server 192.168.87.25:8188` (run_cover.py arguments).
  It uploads guides, downloads takes and copies the AAS reports back. Smoke test in
  `exp_output/fundamentals_acceptance/shard_smoke/`: 8.7 s a take, and waveform correlation 0.967 with the same seed
  on the 5090, so an arm's seeds stay on one box. Scoring (harness) stays on the 5090. The shard needs the VPN up.

- **Listen to the Russian cover fix** (`exp_output/music_symbolic/finals/mp3_ru_fix/`): guide leakage into the
  piano, the alternative bridge words, the line-final «т». Fix itself is done: `docs/research/2026-12-21-ace-ru-cover-noised-start.md`.

## Next for covers

- **Rewrite jazz, then blues, rhythm-first (2026-12-23):** Kirill's verdict; rules in
  `docs/research/2026-12-23-long-vowels-and-barks.md`. After one passes by ear: composer validators for syllable length
  in seconds and for lone short pickups; a dropout check in `picks.py`, a check that both
  recognisers hear the product name, and a dropout check on the guide itself before any cover is made.
- **Guide clearance by construction (2026-12-22, built in 55f26a40; jazz GPU check in `exp_output/fundamentals_acceptance/spike_carve/`):** guide.py carves the band under the voice per time-frequency cell (margin about 10 dB) and gates voice-vs-band at 300–3400 Hz and 3–8 kHz on sung windows; design in `2026-12-22-ace-cover-input-math.md`, *Preventing overlaps in future guides*.
- **Band-guide word loss: input-channel curves (2026-12-22, `docs/research/2026-12-22-ace-cover-input-math.md`).** In order:
  (1) channel-split 2×2 on jazz (codes from voice or band × start latent from voice or band) to find which channel loses
  the words; (2) sidechain duck of the band per 200 ms sung window; (3) per-frame hint interpolation voice/band (node
  takes a second guide); (4) CPU linearity check of the VAE encoder, then start-latent band share as a curve;
  (5) lyric attention gain in cross-attention (β 1.2–2); (6) lyric-only guidance (w 1.5–3). Also: guide builder emits
  voice and band as two stems (songfirst Phase B, electro rebuild); keep accompaniment out of the vocal octave;
  per-line ACE lyric coverage for the blues AAB repeats; code disturbance as a CPU preflight gate if it predicts recall.

- **Listen to the English cover fix** (`exp_output/music_symbolic/finals/mp3_en_fix/`): ringing, the alt hook words,
  guide leakage (esp. `umka_v3b_en_cover_fix_3`), the quiet main-song opening. Done: `docs/research/2026-12-21-ace-en-cover-noised-start.md`.
- **P1 next: load Awata's pitch model in the headless renderer** (`ou_headless/Program.cs`, `LoadRenderedPitch`, pexp
  100/60) and run the P1 probe; then P2 vibrato, P3 SoulX-Singer-SVC into ACE's own voice, P4 Oktyabrina for RU.
  See `docs/research/2026-12-21-guide-voice-humanising.md`.
- **ACE as its own guide singer** (idea, 2026-12-21). ACE cannot take a note-level score, so the first guide needs a
  score renderer (OpenUtau). After that, ACE can replace it: (a) self-cover: use a K=2 cover take (its separated vocal
  over our accompaniment) as the guide for another K=2 pass, repeating while kappa holds and guide-voice distance and
  in-note pitch movement rise; (b) SVC of the guide into ACE's plain voice (P3); (c) longer term, a small model mapping
  our score straight to ACE's 5 Hz melody codes, skipping the synthetic singer.
- **Plan (Kirill, 2026-12-21):** spike first with non-commercial parts allowed → non-commercial pipeline for the winner
  → commercial rebuild. Spike: `docs/research/2026-12-21-spike-no-synthetic-voice.md` (RU; arms: control, split guide,
  voiceless guide, SVC guide; blind listening with duplicate and known-different checks).
- **Adversarial review of the no-voice ideas (2026-12-21)**: `exp_output/spike_no_voice/adversarial_review.md`. Code
  aliasing likely does not explain RU K=0 note moves (register prior instead); the spike now tests "Awata out of the
  start" only; training needs its own 1-2 day adapter pilot. Missed routes to try: self-cover, ACE timbre reference at
  K=2, K=1, cover strength < 1 with K=2, low-note-only start, hints as start.
- **Remove the middle man: score straight into ACE** (Kirill, 2026-12-21: "We are scatter gathering again. VoiceBank -
  music - ACE. Why not remove the middle man?"). Researched: `docs/research/2026-12-21-ace-direct-conditioning.md`,
  archive `exp_output/ace_direct/`. Findings: ACE's 5 Hz codes are local 200 ms FSQ indices (6 digits); two digits
  carry pitch voice-independently but alias at 6 and 12 semitones, which matches ACE's K=0 note moves (+6, +12), so
  codes alone cannot pin register; the synthetic timbre reaches ACE through the noised start (the guide's VAE latent),
  not mainly through the codes; detokenized hints are not latents. Next, in order:
  1. **Split the guide** (no code, ~30 min GPU): codes from the Awata guide, noised start (K=2, also K=1) from a
     voiceless render of the same notes (existing RU s1 l8 sine/flute guides; a saw/vowel synth or piano melody line
     from the score). Gate: low-note hits, recall, MFCC distance to Awata, in-note movement, listening.
  2. **Melody-constrained LM codes** (own node, ~1 day): mask the 5 Hz LM's code logits per frame to the score's
     pitch digits; with step 1's voiceless start this drops the voicebank entirely.
  3. Score-to-code mapper trained on ACE's own tokenized takes (2-3 days), if step 2 loses words or timing.
  4. f0 + phoneme-onset adapter on the DiT (zero-init projection or MuseControlLite-style cross-attention, plus LoRA),
     trained on self-generated ACE takes with MIT f0 extraction (1-2 weeks): the end state, no audio guide, no aliasing.
  The voicebank's role shrinks to a performance model (phoneme timing, expressive f0, variance curves) feeding 2-4.
  - **Still relevant? (Kirill asked, 2026-12-21, after the fundamentals plan started.)** Yes, but it is no longer
    urgent. Since it was designed: EN guides became "good" and RU "decent" with pitch motion, and in the electro-swing
    run K=3 did not pull the vocal toward the guide voice. Both weaken the case that the guide's timbre is what sounds
    synthetic. The spike is what tests that directly, and its answer decides one thing: train a score-to-ACE adapter
    (multi-day) or stop that route and keep improving the guide voice (Oktyabrina/CHiAKi). Its remaining cost is about
    2 GPU hours and one blind listening session; the fundamentals work is CPU-only until its acceptance songs, so
    it competes with nothing. Decision: let it finish; do not start the adapter training until it answers yes.
- **RU guides with the pitch model** (cause found and fixed 2026-12-21, `exp_output/guide_pitch_ru/report.md`): not the
  "+" notes (OpenUtau keeps extender notes in the pitch timeline) but Awata's pitch-model dictionary
  (`dspitch/dsdict.yaml`), which types `ru/x` (reduced vowel) as a stop and `ru/y` as a semivowel, so notes sung on them
  became rests with a neighbour's pitch. Fix: voice setting `"pitch_vowels": ["ru/x", "ru/y"]` with
  `load_rendered_pitch` (edb2e6a, 197ae2b); phonemes unchanged. RU pexp 60 is then 0.947 within 15 c (gate 0.95, one
  note short), pexp 100 0.84 (real 20-30 c deviations on short notes). ACE takes (`report_takes.md`): pexp 60 +
  vibrato beats the baseline on recall (0.853 vs 0.784) and skipped lines (7 vs 10), loses 3 points of note hits.
  Open: blind listening of `finals/mp3_guide_pitch_ru/` pairs, then adopt or not.
- **Synthetic-sounding voice in K=2 covers** (listener, 2026-12-21): worst in `umka_v3b_en_cover_fix_3` (the take closest
  to the guide voice by the copy check), still audible in `umka_v3b_en_cover_fix_1`. Not reverb or ringing. Suspects: ACE copies
  the synthetic guide singer's timbre and its flat, stepwise pitch line. Next: measure in-note pitch movement and vibrato
  (guide vs K=0 vs K=2), then try a humanised guide (vibrato, slides, drift), K=1-1.5, and a copy-check gate in picks.
  Principle (2026-12-21): the guide may pass ACE only what we control: notes, rhythm, word timing. Its voice timbre,
  pitch micro-contour, room and accompaniment sound must not survive. The FSQ melody codes carry little of these; the
  noised-start latent (K=2 keeps about 10% of the guide signal) carries all of them. So test start latents that hold
  our melody without the synthetic singer: a humanised or different guide voice, a plain-tone guide, or a smoothed latent.
  First to try: K=2 with `--timbre-ref` set to the separated vocal of ACE's own plain take (a natural ACE voice). In the RU
  spike (H3) it was scored on melody only, at K=0; its effect on how natural the voice sounds was never measured. Also a
  voice description in the caption. Heavier: a voice LoRA for ACE.
  LoRA survey done (`docs/research/2026-12-21-ace-lora-survey.md`): no ready one; optional 30-min probe with the CC-BY
  VocalSet turbo adapter inside the cover path; if needed, self-distil a LoRA from 15-30 natural plain ACE takes (Side-Step).
  Also: a more human guide singer from a better synthesis model, any language (research running 2026-12-21,
  `docs/research/sources/2026-12-21-guide-voice/`). Retest at K=2 on full songs what K=0 excerpts rejected: the EN guide
  with RU lyrics (kappa 0.36 vs 0.455) and a scat guide whose syllables start where ours do ("la", hum and flute lost
  the words because ACE takes its syllable plan from the guide).
- **Listen to the RU main song on G4** (`exp_output/music_symbolic/finals/mp3_ru_g4/`): buzz, opening words, top C5,
  guide leak. If buzz is inaudible, main song on G4 in both languages. Done: `docs/research/2026-12-21-ace-ru-main-g4-guide.md`.
- **Low start level on G4 guides** (both languages): try a G4 guide with a 1-bar piano intro.
- **Buzz** (provisional gate) fails in most K=2 takes. Looked at in `2026-12-21-ace-k3-production.md`: a darker, less breathy
  high band than plain ACE (troughs between harmonics deepen), not copied from the guides (which read lower), no narrow
  resonance. Open: is it audible? If not, raise the threshold or retire the check for covers.
- **Listen: K=3 vs K=2** (`exp_output/music_symbolic/finals/mp3_k3_ab/`, 8 blind trials, fill `answers.md`, score with
  `exp_output/ace_k3_production/scripts/score_listening.py`). The measures favour K=3, but the pre-registered rule kept K=2 on
  single-seed failures, and K=3 copies more guide accompaniment. If Q1 favours K=3 or no call on Q1/Q3: switch the cover
  default to `--noise-start 3` for both songs. Doc: `docs/research/2026-12-21-ace-k3-production.md`.
- **Skipped-lines rule is fragile** with small baselines (one misheard hook in one seed flipped the EN K=3 verdict): count
  lines skipped in >= 2 seeds in future production rules.
- **RU K=3 clicks** (4 clicks in 2 of 8 takes vs a limit of 3): listen to `RU_K3_s4` and `RU_K3_s7` before trusting the
  provisional click check on covers.
- **Old nocturne captions name a composer** (`exp_output/final_v3/scripts/ace_common.py`); rewrite as a style description.
- **Alternative bridge words:** sung on our tune but without words in most seeds; try the 2-bar hook draft
  `v3b_en_c3`, "lengthen" on the bridge only, K=2 with cover strength below 1.0.
- **Line-final «-ит» verbs lose the «т»** (ACE diction, also in plain takes): seed selection with
  `exp_output/ace_ru_cover/probes/endings.py` now; rewrite those line ends to open vowels later.
- **Upstream `cover-nofsq`** (raw latent as cover source) is untried.

## More natural motion for Russian guides

- Listener: RU pexp60fixvib "decent", pexp60fix "ok-ish, hope for better"; EN shows more motion sounds better (pexp100 > pexp60).
- RU pexp100 after the vowel fix still lands 0.84 of notes within 15 c (needs ~0.95).
- Ideas: (a) pexp100 with each note's median pulled back to the score pitch (keep the model's motion, remove the offset);
  (b) pexp60 with stronger or wider vibrato and scoops/overshoot on note starts; (c) one syllable per note in RU layouts.
  (a) is cheapest: a post-load pitch-curve correction in the same place vibrato is added.

- Expression-capable guide singers (2026-12-21, Kirill: Oktyabrina "is a go", electro-swing stays priority): Oktyabrina
  (tension, voicing; commercial needs permission) and CHiAKi (breathiness, tension; commercial-clear) as RU guide arms.
  **Guide gates done** (`exp_output/guide_singers_ru/`): Oktyabrina pexp60 + vibrato + tension -20 / voicing 85
  (`okt_pexp60vib_var`) passes every gate, GigaAM 0.931; listening clips `exp_output/guide_singers_ru/listen/`.
  **ACE takes done** (`exp_output/guide_singers_ru/ace/report.md`): K=3 beats K=2 for every guide; Oktyabrina A K=3
  best by the measures (recall 0.927, skipped 2,0,1,0, ring 9.8; Awata K=3 0.917, 1,1,1,1, 11.3); Oktyabrina B K=3
  best notes (0.997) but drops the bridge (lines 16-19) in 7/8 takes. Next:
  - **Listen**: `exp_output/music_symbolic/finals/mp3_guide_singers_ru/` (B K=3 vs Awata K=3, 8 trials, fill
    `answers.md`, score with `ace/scripts/score_listening.py`).
  - Build the A K=3 vs Awata K=3 set with a bridge excerpt (104-134 s) if the measures are to be tested by ear.
  - Why B drops the bridge: render B's tension/voicing offsets everywhere but the bridge (one guide, 8 takes).
  Ask the Oktyabrina author before any non-private use. CHiAKi: no takes as is.

- Voicebank internals, Frankensteins, voice travel: **researched**, `docs/research/2026-12-21-diffsinger-voicebank-architecture.md`
  (archive `exp_output/diffsinger_arch/`). No shared base or embed space across banks; vocoders swap freely; no LoRA
  exists. Follow-ups:
  - **Listen: Awata + CHiAKi vocoder** (`exp_output/diffsinger_arch/listen/probe_c04.mp3` vs `probe_c01.mp3`); if not
    worse, A/B it as the guide vocoder through ACE (Apache-2.0, removes the NC-vocoder question). One config line.
  - **CHiAKi variance curves in the headless renderer**: done without code: OpenUtau runs the variance model on every
    render and our `curves` key sets offsets (`2026-12-21-guide-singers-ru.md`). CHiAKi constant offsets (tension -20,
    breathiness +25) cut buzz 10.3 -> 8.2 dB but not words (recall 0.84, line skipped). Still open: per-phrase random
    TENC/BREC offsets written into the USTX by a Python step (like `add_vibrato.py`), no Program.cs needed.
  - **Awata custom voice colours**: write mixed `.emb` files (within ~1.5x of a stored colour; extrapolation saturates)
    and pick by ear and by ACE copy metrics.
  - **Seeded renders**: DiffSinger's flow sampler draws fresh noise per render (run-to-run vowel-envelope distance about
    half a voice-colour step); seed or fix the noise before fine A/B work on voice colours.
  - **Cross-voice morph** only through SVC with an interpolated speaker vector (with P3), or a jointly trained bank.
  - **Own licensed voicebank** (contracted singer, 0.5-3 h, tension+voicing on): only if the cheaper levers leave ACE
    copying synthetic artefacts.
  - Oktyabrina/Daisuke: every lever, including vocoder swap, stays private until the author grants commercial permission.

## Is the electro-swing run a fair weak-beat test? (Kirill asked, 2026-12-21; twin built same day)

The run now tests both halves (`docs/research/2026-12-21-electro-swing-acceptance.md`, *Pushes survive versus pushes
sound right*):
- **Survive: answered.** The no-push twin (`exp_output/electro_swing/acceptance/scripts/build_nopush.py`, verified by
  `probes/verify_twin.py`: 0 pushes left, only the pushed syllables and the held notes differ, accompaniment identical).
  Seed-matched twin covers for the top 4 picks per language: the pushed takes land 0.58-0.88 at the push onset, the twins
  0.12-0.25 there and 0.67-0.88 on the beat. Push-kept is reported on every final cover.
- **Sound: waiting on Kirill.** 8 blind forced-choice pairs (pushed vs twin, same seed, same 40 s, -16 LUFS):
  `exp_output/music_symbolic/finals/mp3_electro_swing/weak_beat_ab/`, key in `exp_output/electro_swing/acceptance/results/weak_beat_ab_key.md`.
- Still open: one device only (eighth anticipation onto beats 1 and 3, verses only); swing and pushes still both move
  syllables (the twin keeps the swing, so the pair isolates the pushes); widen the device set (pickups, offbeat starts,
  chorus pushes) in the fundamentals slices.

## Electro-swing render follow-ups (2026-12-21 acceptance run)

- **Score-level swing into `scripts/music_symbolic/build.py`.** Today it is `exp_output/electro_swing/acceptance/scripts/swing_tempo.py`
  (the alternating eighth tempo map; beats fixed) plus the `guide_swing.py` wrapper (guide.py's breath filter uses flat time).
  Make swing a tempo stage option and fix guide.py's breath filter to use the build's tempo map.
- **The cover K for fast melodies.** K=2 loses notes at 122 bpm, and K=3 holds them but copies more of the guide's
  accompaniment. Options: a lighter guide accompaniment at K=3, or a per-tempo K rule.
- **K=3 synthetic-accompaniment check.** Listen for the guide's bass and stabs in the K=3 picks.
- **RU twins ring more** than their pushed takes (+1.6 to +4.5 dB; the EN twins ring less): more seeds per twin to tell
  seed noise from effect.
- **Note fidelity at 15 c fails on fast guides** (0.87 EN): short notes never settle; use note hits at 50 c or a
  duration-weighted gate.
- **Build quirk:** the swung build's last note-off sits 1e-4 s past a bar line, so one extra tail bar (104.3 s vs 102.3 s).

## Melody gate for humanised guides

- Done in vamp-interface (2026-12-24, test bench 1.5): the gate counts notes, not frames (`docs/research/2026-12-24-measure-repair.md`). Still to do: songfirst.
- A take ranking on the new numbers, with dropouts and the product's name (`picks.py` ranks by kappa).
- Pitched EN takes fail the provisional start-level gate in 3 of 4; cause unknown.

## Publishing

- **Product idea: interactive music-theory playground (Kirill, 2026-12-22).** Follow the pipeline, explain every choice, let the user make it, render any intermediary or the final song, A/B one change at a time. Idea notes: `docs/research/2026-12-22-music-theory-playground-idea.md`. Next: prior-art scan, then brainstorm.

- **Separate repository `songfirst`** (design: `docs/superpowers/specs/2026-12-21-music-repo-design.md`): GitHub,
  private until a clean-machine run passes; makers may sell songs, so defaults must allow commercial use (SongEval
  opt-in); EN and RU, code ported after the RU pitch fix and the guide-voice choice; any OpenAI-compatible LLM.

## Held in reserve

Workarounds we should not need, kept here so they are ready if the main route stalls.

- **A real singer's fragment as a reference** (idea, 2026-12-21). If the synthetic guide keeps leaking a synthetic
  sound into noised-start covers and the guide-side fixes (humanised guide, different guide voice, smoothed start
  latent, K=1-1.5) fail, a human recording can supply what the synthetic singer lacks: natural vibrato, slides, drift
  and a human timbre. The main route stays fully synthetic; this is a fallback.
  - **Test (about 30 s):** one person sings two or three lines a cappella to a click, at the song's tempo and guide
    height (E4 or G4), in the song's language, dry and close to the mic. Cover that excerpt from the human guide and
    from the synthetic guide with the same seeds and compare by ear plus guide-voice distance and in-note pitch
    movement. An excerpt does not judge melody reliably; here it only compares two guides on the same lines.
  - **Use 1, preferred: carry the singer's expression into the synthetic guide.** Measure vibrato rate and depth,
    note-to-note transition time and pitch drift from the fragment, and set the synthetic singer's expression
    parameters to match. One recording improves every song, needs no new sessions and copies nobody's voice.
  - **Use 2, heavier: convert the synthetic guide into the singer's voice** with a voice-conversion model. Needs
    several minutes of singing and the singer's explicit consent.
  - **Cautions:** ACE copies everything in the guide, so it also copies the singer's pitch and timing mistakes and the
    room (record dry). Takes may come to sound like the singer, which needs their agreement. The singer is never named
    in files, filenames or the repo, and the audio stays out of git.

## Styles and meter

- **Genre scan (2026-12-25, `docs/research/2026-12-25-genre-scan.md`):** made; words and tune hold in six genres; the band is thinner
  than without a guide. Waits for Kirill's ear, then: simple drums in the guide or K=2 for genres the guide holds back.

- **Acceptance drafts done on CPU (2026-12-21):** blues_ru_a1, jazz_ru_a1, modal_ru_a1 under
  `data/song_spec/drafts/fundamentals/`, reports under `exp_output/fundamentals_acceptance/`. Follow-ups they found:
  - The staged prompt never declares a bridge key by itself; the jazz bridge key (Eb) was added by hand. Ask for one in
    the plan brief when the form has a B section.
  - Form templates (aaba_32, vamp_16_aabb) assume 8- and 4-bar lines; short chant or 4-bar lines stall them, so both
    drafts used free plans grouped by line pairs. Let a template take lines of half its length.
  - The jazz bridge returns home plagally (Bb7 Ebmaj7 → Bbmaj7) with no F7 turnaround; jazz_ru_a1's section markers
    read a–b–a. Check by ear in the cover task; ACE structure tags must not rely on those markers.
  - modal_soul_jazz now holds its declared mode (`Style.hold_mode`) and has no colour chords; a "colour allowed on
    weak bars" rule would bring them back safely. The modal draft is a near-static Fm7/Bb7 chant (rhythm 0.68) and ends
    on the fifth.
  - The office Kimi key (`kimi-for-coding`) gave auth errors in both runs; the subscription model was used. Re-run
    `kimi login` or check the key.

- **Fundamentals first (Kirill, 2026-12-21): "we need to have good fundamentals. That chromatic chords are supported.
  That weak beat based genres are supported."** Not one push device for one song: the composer, validators and
  scorers must handle chromatic harmony (secondary dominants, borrowed chords, diminished passing chords, Neapolitan,
  augmented sixths, tritone substitution, chromatic mediants) and weak-beat-based genres (beat weights owned by the
  style; anticipations, offbeat phrase starts, pickups, backbeat, offbeat skank, clave/tresillo, swing) as general
  capabilities with tests. And built, not only checked (Kirill: "We don't just test for this. We need to build for
  this as well. So when we want blues or jazz they become the tools we use."): the composer must produce these devices
  and the renderer must play them; first consumers are a `blues` style and a `jazz_standard` style, each ending in an
  acceptance song. Order (Kirill, 2026-12-21: "We can't really build jazz or electroswing without those tools
  supported"): fundamentals first, genres on top. The running electro-swing acceptance run finishes as a baseline
  and probe (pushes, swing, the no-push twin), not as the finished genre; electro-swing is rebuilt on the fundamentals
  together with blues and jazz_standard. Step 1: research and audit of current support,
  `docs/research/2026-12-21-composer-fundamentals-audit.md`; then design (brainstorming), plan, build.
  - **Audit done (2026-12-21)**, probes `exp_output/composer_fundamentals/probes/`. Biggest gaps: chord function read
    from the root only (V/V = predominant, aug6 = tonic substitute, no applied-chord target); G3 in-key share fails
    chromatic and modal melodies (secondary dominants 50 %, mixture 40 %, blues 75 %, Dorian 75 %); German sixth
    flagged wrongly; Picardy scores cadence 0; held tonic after V–I breaks the cadence check; no modes (`key: F dorian`
    rejected); pushes only in electro_swing; dense 16ths, triplets and pickups across lines cannot be written; blues
    AAB blocked by the group and open-line rules; renderer 4/4 only, two textures, no swing/backbeat/walking/comping;
    ACE time signature fixed at 4 (accepts 2/3/4/6).
  - **Slices (about 33 days)**: meter and beat weights (2.5 d), Roman-numeral analysis and cadence reading (3),
    chromatic melody rules and a fair in-key share (2), modes and scales (2.5), syncopation as style data (2),
    triplets and pickups (2), form templates and non-functional harmony (2.5), texture library and feel (4),
    syncopated text setting (1.5), modulation (2), odd and mixed meters (2), dynamics/articulation/voice types (1.5),
    then acceptance: blues (2), jazz_standard (2), modal soul-jazz Umka last (2). Next: design (brainstorming).

- **Goal set (Kirill, 2026-12-21): "We need to build all of those and then try again for Hancock version (let's say
  Cantaloupe island) of Umka."** Build every fundamental in the audit; the acceptance song is the Umka song as modal
  soul-jazz in the manner of Herbie Hancock's "Cantaloupe Island" (1964): a Dorian minor vamp, a repeating piano
  ostinato, non-functional chord moves (a minor vamp moving to chords a third/half step away), straight-eighth
  funky jazz groove with syncopated bass and comping, a 16-bar form with a horn-style head. Instrumental sections are out of scope (Kirill: "We can skip the instrumental
  sections. They are not the goal. But mastery of other music theory basics is.").
  Style only: our own melody, riff, chords and lyrics, no quotation of the original riff or tune; the artist's name
  stays out of filenames, captions use descriptive terms. Fundamentals it needs: modes (Dorian), riff/ostinato and
  non-functional harmony, chromatic/modal chord moves, straight-eighth syncopation and anticipations, comping and riff
  bass patterns, form beyond verse/chorus, arrangement roles (piano, bass, drums,
  horns).
- **Compare with existing music frameworks (Kirill, 2026-12-21):** "strange that we missed those, others don't have
  those; and if they do, what else did we miss?" Research done (see the next lines): music21, Tonal, Band-in-a-Box, Impro-Visor,
  Hooktheory, GTTM/Melisma, CHORAL, jazz chord grammars, Magenta/Anticipatory/ChatMusician/MuseCoco/FIGARO,
  lyrics-to-melody systems; reuse with licences; why we missed it (process gap); added fundamentals.
  `docs/research/2026-12-21-music-frameworks-comparison.md`, archive `exp_output/music_frameworks/`.
  Steer (Kirill, after the audit's 15 slices / ~33 days): "way more than I expected … find some (hopefully active)
  foundational project … this is just group math with weird names. I'd expect 3-4 slices." Then: "I don't want to
  force algebra here (though the move to quarter-tones will be easy if we do), it was more a comment on the
  estimate." So: adopt a foundation library (probe it on the audit's failing cases), build only what it lacks,
  3-4 slices; easy quarter-tone extension is a side benefit, not a driver. Decision rule (Kirill): "So if a good fit
  let's do algebra. If not let's just bring in / implement the theory." And: "3-4 is gut feeling. It might be wrong.
  But let's not make every weird Italian name into a slice" — slice by shared mechanism, not by named device.
  And: "do examine the possibility of building it on top of a good algebraic core. I am not a musician. Not great at
  music theory. But I do understand algebra." Reviewability by the owner in algebraic terms counts for the core;
  the comparison sketches it (objects, operations, a glossary from named devices to algebra) and checks prior art
  (pitch-class set theory, neo-Riemannian PLR, Lewin's transformational theory, Tymoczko, Mazzola).
  **Done:** `docs/research/2026-12-21-music-frameworks-comparison.md`.
  Next: rebuild the fundamentals on music21 in four slices by mechanism instead of the audit's 15: harmony on music21
  (Key with mode, RomanNumeral in the local key, our layer for applied targets from the next chord, cadences on
  harmonic change, resolutions, keys per section; ~3 d), meter and rhythm on music21 (TimeSignature groupings as the one
  weight source, syncopation tolerance per style, fraction grid, pickups, real time signatures in render/MIDI/ACE; ~3 d),
  style as data plus form and briefs (modes, chord menu as RN figures, cadence policy, form templates, the algebra
  glossary in the handbook; ~2 d), performance layer (walking, comping, riff, kits, swing/feel map; ~4 d); then blues,
  jazz_standard and the modal soul-jazz song (~3 d). Rules: validators use the declared key, never `analyze('key')`;
  every theory rule gets an algebraic property test run against music21; a review compares code with the design's
  "use X" lines. Also from the comparison: voice leading, inversions and bass motion, non-chord tones, harmonic rhythm,
  hypermeter, phrase types, tension curves, chord scales, pitch spelling, round-trip analysis, motif operations, ranges.
- **Design written (2026-12-21):** `docs/superpowers/specs/2026-12-21-composer-fundamentals-design.md` (four slices on
  music21, guards, rulings). Design probes `exp_output/composer_fundamentals_design/probes/` found: music21's
  `ChordSymbol` reads `Bb7` as B7 and rejects 38 of our 110 spellings, so our chord grammar stays (emitting spelled
  music21 chords); our weight scale stays, rank-equivalent to music21 `beatStrength`; electro-swing drafts are not
  yet in the regression snapshot (add first); modes, groupings and triplets must travel in the sidecar (vendored ABC
  cannot say them). Next: builder check, then the implementation plan.
- **Why we are not using all of music21 (Kirill asked, 2026-12-21).** Checked in the repo the same day: music21 is used
  only at the edges — MusicXML export and read-back (`to_musicxml.py`), the phrase corpus and its key estimate
  (`phrase_corpus.py`), score parsing in the harness (`music_eval/evaluate.py`), the build env. The v2 design
  (`2026-12-20-music-studio-pipeline-design-v2.md`, *The theory layer*) planned music21 for the theory itself: Roman
  numerals and key estimation, `voiceLeading` checks, neo-Riemannian transforms. But the song-spec scorer (3235ec39) and
  the staged composer (28d9de6d), both built 2026-12-20, wrote their own chord parser, function-from-root rule, beat
  weights and scale tables, and nobody went back to the plan. That is the process gap: a design said "use the
  library", the implementation hand-rolled it under time pressure, and no review compared code to design. Whether
  music21 really has everything is not yet established: it is a representation and analysis library, so it should
  cover keys and modes, Roman numerals incl. applied chords, meters with groupings, tuplets; it does not generate songs,
  play accompaniment, swing, or set text. The comparison is probing it on the audit's failing cases.
- **Other fundamentals to review (Kirill: "Let's review what other fundamentals we are forgetting", 2026-12-21).**
  Candidates, with a quick code check (`scripts/music_spec/`) where done:
  - Scales and modes: only major and minor degree tables; no Dorian, Mixolydian, Phrygian, Lydian, harmonic/melodic
    minor handling, pentatonic, blues scale (grep finds none). Modal and riff-based songs (rock, folk, funk) need them.
  - Non-functional harmony: pedal points, ostinato/riff songs with no progression, power chords, quartal voicings,
    harmonic rhythm that varies by section.
  - Rhythm beyond the grid: triplets and tuplets inside simple meter, fermatas, ritardando/rubato, tempo changes by
    section, pickup bars (none found in spec/staged).
  - Form: sections exist per lyric line (verse/chorus), but intro/outro, pre-chorus, bridge, instrumental breaks,
    AABA, 12-bar, key change for a last chorus, and endings (final cadence vs fade) are not first-class.
  - Melody craft: motif and its development (repetition, sequence, variation), hook placement, phrase lengths other
    than 2/4 bars (3- and 5-bar phrases), range and tessitura per voice type.
  - Text setting: melisma vs syllabic as a style choice, repeated lines and words, rhyme placement, RU/EN stress
    rules under syncopation.
  - Texture and arrangement: second voice and harmonies, call and response, countermelody, bass line types (walking,
    pedal, riff), instrumentation per style, section contrast and build.
  - Dynamics and articulation: no dynamics, accents, staccato in the spec; the guide has one legato rule.
  - Feel: groove microtiming templates (laid-back, ahead), humanised velocities.
  - Voices: male/female ranges, duets.
  - Scales beyond 12-TET: the quarter-tone branch exists as research; maqam and others not covered.
  Folded into the fundamentals audit.
- **Meters (Kirill asked 2026-12-21: how are other meters, e.g. 5/4, supported?)** Checked in code the same day:
  - Composer plan: `styles.METERS` allows 2/4, 3/4, 4/4, 6/8, 12/8 (common practice); electro-swing allows 4/4 only.
    5/4, 7/8 and other odd meters are rejected by `validate_plan` ("meter must be one of …").
  - Scorer: `Spec.metric_weight` is generic (any n/d; 6/8-type compound beats handled), but for odd meters it knows no
    secondary strong beat: 5/4 as 3+2 or 2+3 gets weight 0.75 nowhere; additive groupings (7/8 = 2+2+3) are unknown.
    `staged.beat_eighths` treats only 6/8 and 12/8 as compound.
  - Renderer: `music_symbolic/score.py` raises "only 4/4 is supported"; MIDI export writes 4/4 always; the
    electro texture needs 4/4. So only 4/4 songs render end to end; 3/4, 2/4, 6/8, 12/8 can be composed but not
    rendered; 5/4 and 7/8 cannot be composed.
  - Needed: meters as style data with explicit beat groupings (5/4 = 3+2 or 2+3, 7/8 = 2+2+3 …) driving weights,
    rhythm feasibility and text setting; renderer and MIDI with real time signatures and accompaniment patterns per
    grouping; ACE caption and guide must carry the meter. Part of the fundamentals audit.
- **Jazz style profile.** Asked 2026-12-21: will the weak beats be handled in jazz? Not today.
  - **Started 2026-12-21. First target: electro-swing** (swing-era melody and harmony over dance production,
    in the manner of Parov Stelar). Research: `docs/research/sources/2026-12-21-jazz-style/`.
    Second stage: a `jazz_standard` profile (walking bass, comping, ii–V harmony, AABA), same design doc:
    `docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md`.
  - Beat weights are hard-coded (`scripts/music_spec/spec.py` `metric_weight`, `staged.py` `weight`): beat 1
    strongest, beat 3 next, 2 and 4 weak. The `Style` profile does not own them.
  - **Pushes:** a stressed syllable sung up to an eighth before a strong beat and held over it should count as on
    that beat. Today it fails `stress_on_beat` (0.8) and is scored as syncopation in `score_spec.py`.
  - **Swing:** eighth pairs long-short. Durations are straight in the spec and in the guide render
    (`scripts/music_symbolic`); needs a swing ratio at render time.
  - **Backbeat:** accents on 2 and 4 belong to the accompaniment, not the words. The guide's steady
    accompaniment (`scripts/music_symbolic/accomp.py`) has none.
  - Plus the constants the handbook already lists as not in the profile (M8 in
    `docs/research/2026-12-20-composing-process-handbook.md`, *Known gaps*): step sizes, gap-fill return,
    held line end, beat window, "start on I", the major/minor degree tables, `similar_lines` thresholds; and a
    jazz handbook section (how its chords are built and resolve; `stable_extensions` 9th and 13th).
  - ACE does not swing from the caption alone (plain ACE 0.98-1.07, acceptance run 2026-12-21); in cover mode it
    follows the guide's timing, so the guide must swing (score-level swing, see *Electro-swing render follow-ups*).
  - Estimate: about a day with tests. Do it when a jazz song is actually wanted.
- **12/8 pattern textures** (slice-4 fix round 1, 2026-12-21). The pattern engine's textures (`blues_shuffle`,
  `jazz_swing`, `soul_jazz_riff`) render 4/4 only (`patterns.SUPPORTED_METERS`; `styles.check_profile` fails a style
  that offers more), so `blues` dropped 12/8 (a shuffle is 4/4 plus the feel map) and `jazz_standard` and
  `modal_soul_jazz` are 4/4 alone. To do: a slow blues and a jazz ballad in 12/8 (the jazz report, line 403, offers
  12/8 for ballads under ~80 bpm): boogie, walking, comp and kit figures over dotted-quarter beats, then add 12/8
  back to the styles.
- **Wyschnegradsky quarter-tone branch.** Research: `docs/research/sources/2026-12-20-music-theory/report.md`,
  design table in `docs/research/2026-12-20-music-studio-pipeline-design-v2.md` (*The microtonal branch*).
  - Symbolic route: about a day. Spec in cents (decimal `alter` or a cents sidecar); piano as two sfizz channels a
    quarter-tone apart (his own two-piano method); vocal via OpenUtau per-note `tuning` cents (the pitch
    predictor may snap to semitones); checks on a cents grid; Manual of Quarter-Tone Harmony as an
    interval-naming table.
  - **The ACE route is the open question:** ACE-Step was trained on 12-tone music and cover mode passes the
    melody as 5 Hz codes, so quarter-tones will probably be pulled to the nearest semitone. Measure f0 deviation
    in cents on a cover of a quarter-tone guide before planning more.
  - The real risk is aesthetic (it can sound out of tune), not technical.

## Sound

- **Openings start quiet and thin** (provisional start-level gate fails on most main-song takes, −4 to −6 dB).
- **Lower voice:** ACE holds this voice at F#4–G4 whatever the guide. Needs a lower-voiced timbre reference
  recording, or the symbolic route.
- **Metallic ringing on E4 guides** in English covers (14 dB, gate 12); a G4 guide fixes it for the main song only.

## Words

- **English stress control:** untested; the stress study's English lines were garbled.
- **Alternative-song hook lines:** 1-bar hooks are flagged as fragments; the 2-bar draft `v3b_en_c3` is untested.

## Measurement

- **More ratings for the harness gates:** the provisional gates (RU recall, start level, trailing silence,
  register, buzz, clicks) need listener ratings to be validated. Grading packs:
  `exp_output/song_spec/listening/final-v3-2026-12-21/` and the Russian MP3 set in
  `exp_output/music_symbolic/finals/mp3_ru/`.

## Symbolic route

- **Clicks in three synthetic-voice masters** (en_s5, ru_S3, ru_s5_awata) fail the click gate; they are guides only.
- **A second review of the v2 fix code** (low priority).
- **Intro quote crashes when the draft ends in rests** (pre-existing, found in slice 4, 2026-12-21).
  `scripts/music_symbolic/score.py` line 247, `up = 12 if max(p for _, p, _ in quote) + 12 <= 84 else 0`: when
  `build_song` must add a two-bar intro and the draft's last two bars are rests, `quote` is empty and `max()` raises
  `ValueError`. Fix: quote the last two bars that have notes, or add a plain chord intro when there are none. The
  slice-4 test fixtures put their rest first to avoid it.
- **Blues and jazz covers lose words (2026-12-22).** Word recall 0.07 to 0.30 and 4 to 6 skipped lines on every blues and jazz take (modal: 0.95, 0 skipped), melody and feel fine. Root-cause investigation running; then the blind K=2 vs K=3 pairs and best takes per song (`exp_output/fundamentals_acceptance/scripts/make_pairs.py`, ready) and the MP3 README. Doc: `docs/research/2026-12-22-fundamentals-acceptance-covers.md`.
- **Voicings and the leading note** (2026-12-23, found by the review of the dominant lesson). `patterns.rootless_voicing` fills
  chords with the raised leading note in non-dominant chords, so iv7 in minor pulls like a dominant. Fix in progress. General
  lesson: check theory claims on the notes that sound, not on the chord symbols.
- **Lesson idea: one note makes the pull.** B7 against Bm7 before E minor: the same chord with and without its leading note.

## Product strategy: playground makes jingle writers (parked 2026-12-23)

Kirill: come back to it once all other tasks are done. Everything, including the list of next steps, is in *Parked* at the
end of `docs/research/2026-12-23-product-strategy-playground-to-jingles.md`.

## Guide voice is not clear for selling (found 2026-12-23)

Report: `docs/research/2026-12-23-rights-check-pipeline-output.md`. Checked against the installed files: Awata's vocoder is
`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` (CC BY-NC-SA 4.0), and its readme lists CSD, M4Singer and Tohoku Kiritan.

- Private work and listening go on with Awata. **Nothing sung by Awata, or covered from an Awata guide, is sold.**
- **Before the playground goes online:** change the voice, or decide knowingly that it stays strictly non-commercial. Add
  a credits page (voice, Salamander piano by Alexander Holm, fonts, libraries) and a note that the songs are AI-made.
- **Replacement to test:** CHiAKi, whose terms allow paid work and use as a guide, with credit. Known problem from our
  RU test: it loses words and sounds buzzy. It may matter less now that the covers start from a noised guide: retest.
  **Retested 2026-12-23** (`docs/research/2026-12-23-chiaki-guide-retest.md`): covers keep the words as well as Awata's (.91-.93
  against .91), no skipped lines; note starts are looser. **Kirill, 2026-12-24: "I like CHiAKi"**: default RU guide voice. Next: English and blues
  (running), then the playground's sung stems, where the guide voice itself is heard and CHiAKi's words are weaker.
- SongEval and MuQ are non-commercial too, even as checks: leave them out of any paid service.

## Playground languages (Kirill, 2026-12-23)

"Let's add i18n to our playground. Ru and Eng for now." State before this: all interface, lesson and step texts exist in
both languages, chosen from the browser and switchable. Gaps: the browser tab title is always English, and the English
pages quote and show the sung words in Cyrillic only. Being fixed now: Latin syllables, meanings, a translation of the song.

Not decided: whether English visitors should get a song sung in English. It would need its own words, guide and takes.

**Decided (Kirill, 2026-12-23): "Full ENglish version as well."** The English site gets its own song sung in English: same
tune, chords, rhythm and bars as the Russian jazz, so both languages share the lessons; new words, guide, takes and lesson
quotes. Draft and reviews: `exp_output/fundamentals_acceptance/jazz_en/`.

## Missing playground lessons (2026-12-23)

Compared with eight theory courses and books: `docs/research/2026-12-23-missing-theory-lessons.md`. Main gap: the lessons
start in the middle, with "home" and "key" unexplained by ear. Suggested order: home note, major or minor, phrase endings,
swing, why a tune sticks, form, words and tune; blue notes any time (audio exists). **Chosen 2026-12-25 (Kirill: "Let's build all the lessons").** Design: `docs/superpowers/specs/2026-12-25-all-lessons-design.md`. Open: do listeners hear blue notes and the three genres as meant? **Built 2026-12-25 in both languages (dc7b7552): these seven and "What makes a genre?".** Not confirmed by ear: blue notes, the three genres, the phrase endings. Still to build: "Guess the word", "Make it darker" (both need listener tests first). **Second review the same day** (`exp_output/pipeline_runs/2026-12-25-lesson-voices/reviews/second/`): texts fixed; A and B swapped in swing, motif and form, because A was the fitting answer in 10 of 11. Left for the ear: (1) phrase ends: under "go" / «час» the jazz piano plays the home chord without the home note E (0.2 % of the band's energy; the bass has it one beat earlier). If A does not sound finished, give bars 10, 18 and 34 root and fifth, and re-check every lesson on that band; (2) whether the three genres are recognised, the English ones first. Small and open: bar 1 of the genre songs is almost silent; one possible click in English pop at 30.8 s.

## The number guide (Kirill, 2026-12-24)

A long mathematical guide to the whole pipeline: the path of one vector from written note to finished sound, every network and
operation, control, improvement, training, backward pass and LoRA. Brainstorm first, then plan, then write. Outline and open
decisions: `docs/superpowers/specs/2026-12-24-number-guide-outline.md`.

Pilot chapter: `docs/number-guide/generator.md`. Improvements found on the way are collected in `docs/number-guide/findings.md`; the encoder's
jitter is now under control (`--jitter`, off by default). Next: test whether the seven lyric-reading heads can warn about lost words.

Parameter book: `docs/number-guide/parameters.md` (136 settings; ranked never-tried list and the places where our own documents disagree are at the top).
Heun sampler, extra steps and chunk mask 2 were tested on 2026-12-24 and closed: no gain (`docs/research/2026-12-24-ace-sampler-experiments.md`). Next candidates: DCW, word push, repaint.
Rounding of the guide's codes (2026-12-24): ComfyUI differs from ACE's authors. Numbers are mixed (jazz a little better, blues worse), so it waits for Kirill's ear; if they like it, make it a per-song switch in our node. A bug report to ComfyUI needs Kirill's word.

**Order after the reviews (2026-12-24):** the ranked list is in `docs/number-guide/README.md`. First repair the measures (gate on notes, no random noise in the pitch reading, list of words only spelled differently), then the line rule in the composer (at most 11 s per line, at least 1 note per second) and guides a whole number of latent frames long (ComfyUI cuts 18 ms off the start today).
**Done the same day:** measures, line rule and guide length (`docs/research/2026-12-24-measure-repair.md`).
Done 2026-12-24 (`docs/research/2026-12-24-rewrite-lost-words.md`; left: «а динозавр орёт», the English "Umka", and the bench reads "10" as not "ten"). Places that need other words, not more seeds: blues «киоск, и где», «за», «Умке», «завис»; English "'em", "ten at", "Umka", "Umka's". «Будит» and «экраны» in the jazz mostly only look lost: one check by ear.

## One guide, with an "under the hood" part (Kirill, 2026-12-24)

Kirill: "I still want the full vector "voyage". So it can stay as separate doc we work on first." Then: "It can (an arguably should) be one guide. Just not depth. More like under the hood part for LLM enthusiasts."

**Order:** first the full number guide as a document (`docs/number-guide/`), whole path, every network. Then the interactive guide.

- **The guide:** for people learning music, refreshing it, or learning our software. This is the playground with lessons, already started. It is complete without the other part.
- **Under the hood:** a part of the same guide for LLM enthusiasts with a computer science or maths background (Kirill). So matrices, dot products and derivatives need no
  introduction; machine-learning words and musical words do. It covers how the networks turn numbers into the sung word they just heard. Made from the number guide. Optional, and not called a level or depth.
- Same songs, same player. A lesson can link to the matching place under the hood, and back.
- The song is a way into LLMs: tokens, embeddings, attention, softmax, residuals, training and LoRA are the same ideas. Our generator is not an LLM, but it reads the caption with one (Qwen3), and ACE's song planner, which we keep
  switched off, is one. Say clearly what is shared and what is not (noise to music against next word).
- **First piece to try:** "Where do the words live?" (seven heads off: the words vanish, the tune stays).
- Audio and numbers made in advance, so no GPU for the site. Nothing goes online without Kirill's word.
- **Design (2026-12-25):** seven short pages, page 1 first: `docs/superpowers/specs/2026-12-25-under-the-hood-design.md`. **Start page and page 1 are built (2026-12-25)**, `#/hood` and `#/hood/words`; Kirill chose the LLM enthusiast as the first reader. Next: try them with Kirill and two or three people who know LLMs (`docs/guides/playground-listeners-check.md`, *Under the hood*). Pages 2 to 7 only if they read the numbers.
- **Idea, a harder control (2026-12-25, from the content review):** our C heads are the strongest others in layers 2 to 6 only. Layers 7 to 22 have much larger ones (the top seven add up to 590 against 82 for the reading seven, first step, one take; larger states later in the network not corrected for). Switch off seven of those and see whether the words stay. If they go as well, "switch it off and see" says less than we think.
- **Seven strong other heads off, Russian jazz (measured 2026-12-25):** 89 % of the notes right, so the control keeps the tune too. All three songs were measured again with the repeatable pitch reader; the older tune numbers moved by at most 1.2 points.

**English covers sound "a bit synthetic", more than the Russian (Kirill, 2026-12-24; not critical).** Heard blind with three guide voices: CHiAKi plain good and without tremble (now the English default), Awata good and softer decent, both with a slight tremble. The buzz number does not follow the ear. Next, if wanted: guides without vibrato on short notes. Also: set the buzz limit again for bench 1.5. `docs/research/2026-12-24-rewrite-lost-words.md`.

**Many listeners through the playground (Kirill, 2026-12-24).** Give it to different people; answers save and report themselves. Proposal: `docs/research/2026-12-24-listeners-through-the-playground.md`. It will run on the office network, GPU boxes make takes ahead. Not built.

**Playground voice and credits (2026-12-25): done, waits for Kirill's ear.** CHiAKi sings both songs, the English one has the new words, and there is a credits page. Words in the voice alone are less clear than Awata's (Russian about 0.66-0.82 against 0.87-0.90). Next in group 1: the answer server, "Help us choose", "Something sounds wrong", the report. `docs/research/2026-12-25-playground-chiaki-voice.md`.

**Interactive orchestra (2026-12-25, idea).** Music composed live from a conductor's wishes. First spikes: DEMON (our generator, live) and a never-stopping score with sampled instruments; then the large research on input. `docs/research/2026-12-25-interactive-orchestra.md`. Every experiment step is timed: `docs/guides/timing-experiments.md`.

**Human-led iteration, the "Workshop" (2026-12-25, proposal).** Point at a place, say what is wrong, get two or three one-change versions, compare, keep, lock. First version: 8 bars, quick sketch only. `docs/research/2026-12-25-human-led-iteration.md`.

**Composer capability test (2026-12-25, proposal).** Theory is used as a grammar check; missing: a tension curve, planned motifs, hooks, dynamics. Test: public-domain tunes through our chain, then an anthem brief in three arms, blind. `docs/research/2026-12-25-composer-capability-test.md`.

**Genres in the playground (2026-12-25, proposal).** No redesign: add a "which genre do you hear?" question type to "Help us choose", and later one lesson, "What makes a genre?". Waits for Kirill's answers on the genre scan. `docs/research/2026-12-25-playground-and-genres.md`.

**First jingle (2026-12-25).** 15 s, Russian, made by hand; three takes wait for Kirill's ear. Words are heard worse than in full songs; «музей» is weak in every version. Next, after the verdict: a two-line jingle form in the composer, other ideas for the same brief, a version without singing, a 2-3 s logo. `docs/research/2026-12-25-first-jingle.md`.

**From the DEMON reading (2026-12-25, `docs/research/2026-12-25-demon-analysis.md`), not started:** (1) time one ACE take in parts; if loading dominates, a small program that keeps ACE loaded; (2) DEMON trial with one Russian guide: do words and tune survive (needs Kirill's yes: 18 GB download, 40 GB disk);
(3) freedom per moment of the song, morph between two takes; (4) style directions: find the style layers of ACE 1.5, push "brighter" against a random direction; (5) DreamVAE for quick sketches.

**Famous tunes (2026-12-25):** made and ranked, blind set waits for Kirill. Ideas from it: speed up the checks (10 s a take); test whether quick syllables or old words cost Korobeiniki its words.

**Words to music, our Rosetta stone (2026-12-25).** `docs/research/2026-12-25-words-to-music-map.md`. Reviewed by a hostile reader and corrected. Next: (1) "dark" and "bright" in ACE's description against a neutral word, 128 takes, about 11 minutes, pass mark in the document; (2) "darker" with about 20 listeners, made in the score; (3) half-time feel as a band pattern, our best guess for "slower" in songs;
(4) CHiAKi's breath, tension and voice size one at a time; (5) playground: game "Guess the word" first, lesson "Make it darker" after. A word that passes may become a button. Get Livingstone 2010's rule table from a library.

**From the dome (2026-12-25).** Read Friberg 2005 "Home conducting" and Nordin 2024 "Dream" before saying a composing orchestra for visitors is new. `docs/research/2026-12-25-dome-conductor.md`.

**Always-loaded ACE: done with a setting, no program needed (2026-12-25).** ComfyUI without `--cache-none` makes a 101 s take in 0.9 s, sample for sample as before (72 of 72 takes); 2.6 GB program memory, 6.8 GB on the card. Left over: (1) build the voice without the parts a voice-only guide throws away, about 111 s down to 45 s (guess from the parts); (2) make the singing program use the graphics card; (3) a small quick check for live takes. `exp_output/pipeline_runs/2026-12-25-resident-model/README.md`.

**One table of all recordings (Kirill, 2026-12-25: "Our general one test approach is wrong").** `scripts/music_catalog.py`: every take with settings, scores and listening notes; grows down (takes) and across (measures). Verdicts from one song are only hints from now on: compare over songs, `compare` counts songs, not seeds. How to use: `docs/guides/music-recordings-table.md`.

**From the ten DEMON recordings (2026-12-25).** (1) Done: the difference is the rounding of the guide's codes (`exp_output/pipeline_runs/2026-12-25-rounding-many-songs/README.md`). The switch is built, the blind set waits for Kirill (`exp_output/pipeline_runs/2026-12-25-rounding-listening/README.md`); find out why the blues loses notes. `scripts/number_guide/cover_lab.py` and its sisters make mono guides quieter: load them as ComfyUI does. (2) `metallic_buzz` fails 197 of our 233 takes scored with bench 1.5, so this gate says nothing until its limit is set anew for bench 1.5. (3) Korobeiniki (words 0.66-0.69) and the jingle (0.58) are weak in both programs: look at the words and the guide.

**Listeners' playground: built, not opened (2026-12-25).** Left: try it on an iPhone and in Safari, choose the office computer, invite people (Kirill). Later: old against new words as a question of its own, the "What makes a genre?" lesson.
