# Documentation changelog

Major documentation changes, newest first. Research docs are append-only evidence. The topic indexes in
`docs/research/_topics/` hold current beliefs.

## 2026-12-25 — Discipline for research documents

- `scripts/research/check_docs.py` checks dated documents from December 2026 on; rules in `docs/research/_topics/README.md`. Six documents missing from the music index were added.
- New: `docs/research/_topics/reusable-finds.md`, finds that may serve another project later.

## 2026-12-23 — Playground glossary

- `docs/guides/playground-glossary.md`: the music terms of the playground in English and Russian, with the plain word allowed beside each and the wording to avoid. Merged from two term reviews; lessons, step texts, interface and chord labels were changed to follow it.






## 2026-12-21 — Handbook: blues, jazz standard and modal soul-jazz

- `docs/research/2026-12-20-composing-process-handbook.md`: *Styles* now lists five profiles and says a profile is data (modes, chord menu, kinds, harmonic rhythm, voice leading, form templates, feel, texture) printed by the brief; new sections *Blues*, *Jazz standard* and *Modal soul-jazz*, written from the saved jazz-style sources only. *Modal soul-jazz* ends with its source gap and the pages worth saving next (nothing fetched in this slice).

## 2026-12-21 — Handbook: theory as algebra

- `docs/research/2026-12-20-composing-process-handbook.md`: new section *Theory as algebra* after *How chords resolve*: the comparison's device glossary plus the design's vocabulary, each term with its formula on the line of fifths (or the beat-group tree) and the property test that holds the code to it (`tests/music_spec/test_theory_properties.py`, all 15 spelled major keys and their minors). Formulas for Kirill's review.

## 2026-12-21 — Handbook: reference models and the theory review brief

- `docs/research/2026-12-20-composing-process-handbook.md`: new section *Reference models and review* (name the library that models a theory concept, test rules against it and the annotated corpus, never hand-roll a "use X" concept) with the review brief every theory reviewer quotes; *Stage 6* gains its checklist line. Process fix from the composer-fundamentals design.

## 2026-12-21 — Electro-swing acceptance run (render, covers, no-push twin)

- `docs/research/2026-12-21-electro-swing-acceptance.md`: the tessitura ruling, the timing spike (score-level swing in the guide), K=2 vs K=3 covers, the kappa ceiling with note hits as the melody measure, picks, the no-push twin (pushes survive ACE) and the blind weak-beat pairs; archive `exp_output/electro_swing/acceptance/` (`report_render.md`); listening set README `exp_output/music_symbolic/finals/mp3_electro_swing/README.md`; topic index and backlog updated.

## 2026-12-21 — Music frameworks comparison

- `docs/research/2026-12-21-music-frameworks-comparison.md`: our composer against music21, Tonal, partitura, accompaniment engines, DAW theory tools, formal models, ML symbolic composers and lyric-to-melody systems; master table, music21 probed on the audit's cases (28/29), cost and context quirks, algebraic core examined (verdict: design and test language over music21), adoption with licences, four slices by mechanism, process gap, twelve further fundamentals; sources in `docs/research/sources/2026-12-21-music-frameworks/`, probes in `exp_output/music_frameworks/`; topic index and backlog updated.

## 2026-12-21 — Composer fundamentals audit

- `docs/research/2026-12-21-composer-fundamentals-audit.md`: chromatic harmony, weak-beat rhythm, meters and other fundamentals audited against the composer and renderer with probes (`exp_output/composer_fundamentals/`); master table ranked by styles; design direction and 15 slices ending in blues, jazz_standard and modal soul-jazz acceptance songs; sources in `docs/research/sources/2026-12-21-composer-fundamentals/`; topic index and backlog updated.

## 2026-12-21 — Score straight into ACE

- `docs/research/2026-12-21-ace-direct-conditioning.md`: ACE-Step 1.5 conditioning path from the code, a CPU probe of
  what the 5 Hz codes carry (pitch digits alias at 6/12 semitones), and the three routes ranked; archive
  `exp_output/ace_direct/`; topic index and backlog ("Remove the middle man") updated.

## 2026-12-21 — DiffSinger voicebank architecture

- `docs/research/2026-12-21-diffsinger-voicebank-architecture.md`: architecture of the four installed banks from their ONNX graphs and openvpi source, inference and training levers, cross-bank swap table, embed travel probe, licences per lever, ranked recommendation; archive `exp_output/diffsinger_arch/`, sources `docs/research/sources/2026-12-21-diffsinger-architecture/`.
- Topic index entry and backlog follow-ups (CHiAKi vocoder on Awata, CHiAKi variance curves, Awata colour mixes, seeded renders).

## 2026-12-21 — English guide pitch model

- `docs/research/2026-12-21-guide-pitch-model-en.md`: pitch-model guides, gates, K=2 takes vs baseline, the kappa
  caveat and the copy-check shift; archive `exp_output/guide_pitch_p1/`.
- Listening verdict: baselines synthetic, pexp100 + vibrato adopted for English guides.
- RU listening: pexp60fixvib adopted for Russian guides; backlog entry for more natural RU motion.
- Guide-voice questions logged (topic index + backlog): Awata variance embeds, expression-capable banks, voicebank
  internals and Frankensteins, voice morphing, score straight into ACE.

## 2026-12-21 — Russian guide pitch fix

- `docs/research/2026-12-21-guide-pitch-ru-vowel-fix.md`: cause of the Russian pitch-model errors (vowel types in the
  voicebank's pitch dictionary), the opt-in `pitch_vowels` fix, guide-gate table; archive `exp_output/guide_pitch_ru/`.

## 2026-12-21 — Guide voice humanising

- New `docs/research/2026-12-21-guide-voice-humanising.md` and archive `docs/research/sources/2026-12-21-guide-voice/`: our renderer never loads the voicebank's pitch model; ranked fix plan and probe design. Topic index and backlog updated.

## 2026-12-21 — ACE LoRA survey

- New `docs/research/2026-12-21-ace-lora-survey.md` and source archive `docs/research/sources/2026-12-21-ace-lora/`. Topic index and backlog updated.

## 2026-12-21 — RU main song on G4

- New `docs/research/2026-12-21-ace-ru-main-g4-guide.md`: one G4 guide can serve the main song in both languages, pending a buzz check by ear. Topic index and backlog updated.

## 2026-12-21 — Synthetic voice in covers

- New `docs/research/2026-12-21-synthetic-voice-in-covers.md`: diagnosis, ACE control inventory, studio chain for the guide, ranked ideas. Topic index updated.

## 2026-12-21 — English cover fix

- New `docs/research/2026-12-21-ace-en-cover-noised-start.md`: the noised-guide start fixes English covers too; the main song needs the G4 guide against ringing. Topic index and backlog updated.

## 2026-12-21 — Russian cover fix

- New `docs/research/2026-12-21-ace-ru-cover-noised-start.md`: starting from the noised guide makes ACE keep our melody in Russian; cause was the voice's register floor. Topic index and backlog updated.

## 2026-12-21 — music backlog

- New `docs/music-backlog.md`: the not-started music work in one list, including a jazz profile (beat weights, pushes, swing, backbeat) and the Wyschnegradsky quarter-tone branch.

## 2026-12-21 — final songs on lyrics v3

- New `docs/research/2026-12-21-final-songs-v3-results.md` and `docs/runbooks/music-final-songs-v3-verification.md`: four Umka songs (v3, v3b; EN, RU), ACE plain and cover, harness scores, blind pack.
- `_topics/music-generation.md`: open work updated.

## 2026-12-21 — ACE-steered pipeline

- New `docs/research/2026-12-21-ace-steered-pipeline.md` (supersedes the 2026-12-20 final-songs decisions): ACE is the final generator, steered by our score; pauses, cover mode, synthetic-voice diction, the measurement harness, word stress and lyrics v3.
- `_topics/music-generation.md`: current belief and open work updated.

## 2026-12-20 — final songs build

- `docs/research/2026-12-20-final-songs-build-decisions.md`: every decision of the full build and the diction
  gap; `docs/runbooks/music-final-songs-manual-verification.md`: what to listen to and check.
## 2026-12-20 — ACE lyric-coverage node

- `docs/research/2026-12-20-ace-lyric-coverage.md`: our ComfyUI node for ACE-Step's lyric-coverage score,
  validated against Whisper on 64 songs; adopted for best-of-N.
## 2026-12-20 — ReLyMe second grader

- `docs/research/2026-12-20-relyme-second-grader.md`: ReLyMe port evaluated and not adopted; its
  rest-inside-a-word rule added to the phrase checker.
## 2026-12-20 — lyric-import spike

- `docs/research/2026-12-20-lyric-import-spike.md`: the symbolic route (OpenUtau + CHiAKi, Pianist Transformer,
  sfizz) works with five changes; report and scripts in `exp_output/song_spec/symbolic_spike/`.
## 2026-12-20 — third-party copies removed from the public repo

- `docs/research/sources/*/{raw,text,gh,web,api}/` and a copied paper (1,073 files) are no longer tracked; a
  `.gitignore` there keeps them on local disk only. Reports, notes, cards, fetch logs and commit pins stay
  committed. The files remain in earlier git history.
## 2026-12-20 — music: theory basics and grading

- **New:** `docs/research/2026-12-20-music-theory-basics.md` (how music is written, the tonic, cadences
  and phrases, how to grade drafts without a musician's ear), with source archives and three reading notes.
- Drafting comparison: *Blind listening of the winners* (Kirill's ratings, four drafts approved).
- `scripts/research/save_source.py`: detects PDFs by magic bytes, not only by content type.
- Phrase checker (`scripts/music_spec/phrase_check.py`, `phrase_corpus.py`), SongEval on the 16 renders,
  a sung preview (default) and a new blind pack; results in the theory doc's *Results* section.
- **New:** `docs/research/2026-12-20-melody-grading-prior-art.md`: two prior-art surveys (sources archived),
  an LBDM boundary spike, and the revised plan (fix the repetition penalty, port ReLyMe rules, POP909, IDyOM).
- `scripts/music_spec/to_musicxml.py`: MusicXML export with word-aware lyric syllables.
- **New:** `docs/research/2026-12-20-composing-process-handbook.md`: the composer's order of work (plan, harmony
  from the cadences, skeleton, word rhythm, surface), how chords are built and resolve, style profiles; the
  source of the stage briefs and checks in `scripts/music_spec/staged.py` and `staged_run.py`. Five chord and
  resolution pages added to the theory source archive.

## 2026-12-20 — music: studio steps and end-to-end renders

- Demo approval gate (`listening_pack.py`), spec adherence and take selection (`adherence.py`,
  `adherence_batch.py`), song form in lead sheets (`compose.py`), subagent review fixes.
- `2026-12-20-song-spec-drafting-comparison.md`: new section *End-to-end renders and spec adherence*.
- `2026-12-20-music-studio-pipeline-design-v2.md`: new section *Todo: studio steps and model directions
  not yet built*.

## 2026-12-20 — music: song-spec scorer and drafting comparison

- **New:** `docs/research/2026-12-20-song-spec-scorer-design.md` (gates, scores, selection, calibration)
  and `docs/research/2026-12-20-song-spec-drafting-comparison.md` (author drafts vs YuE2, N=3 and N=16).
- **Changed:** the scorer design's G2 row now records the one-transposition revision.
- **New guide:** `docs/runbooks/song-spec-scorer-manual-verification.md`.
- Topic index `music-generation.md` updated.
- **Updated:** the drafting comparison adds Kimi K3.1 Pro as a third drafter and the fixes from two code reviews; its tables are regenerated by `scripts/music_spec/report_tables.py`.

## 2026-12-20 — music: studio-style pipeline redesign

- **New:** `docs/research/2026-12-20-music-studio-pipeline-design-v2.md`. A symbolic song spec drives a rendered
  piano, a score-sung guide vocal and patched RVC. It contains:
  - the decision record (mel stays inside the synthesizer);
  - the spec schema;
  - top and fallback per stage;
  - the parameter table;
  - the checks against the spec;
  - the theory layer;
  - the Wyschnegradsky branch.

  It supersedes v1 (`...-design.md`, kept).
- **New:** `docs/research/2026-12-20-rvc-ab-round-1.md`. Cleaned vs original vocal, RVC settings, and the `RVC_FIXES`
  patch. It covers the results, the flaw in the click metric, process lessons and the listening-test procedure.
- **New reports and source archives:**
  - `sources/2026-12-20-music-pipeline-arch/`: ACE-Step 1.5, RVC and RoFormer separation, code vs paper;
  - `sources/2026-12-20-conditioned-vocal/`;
  - `sources/2026-12-20-symbolic-music/`;
  - `sources/2026-12-20-music-theory/`.
- **Corrected:** `2026-12-20-music-pipeline-shard-run.md` and `2026-12-20-music-postprocessing-approach.md` now carry
  a header note. Their click counts include onsets after silence, and the RVC bugs found later apply to their runs.
- **Updated:**
  - `_topics/music-generation.md`: current belief, read-first list, next steps;
  - `scripts/music_pipeline_shard/README.md`: the cleaning and A/B runbook, and the shard gotchas.
