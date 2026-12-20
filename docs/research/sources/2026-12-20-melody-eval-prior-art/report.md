# Prior art for judging sung melodies from symbolic specs

Survey, 2026-12-20. Question: do papers and code already exist for what we hand-built in
`scripts/music_spec/phrase_check.py`, `phrase_corpus.py`, `score_spec.py` and `adherence.py`?
Short answer: yes for most of the feature work and for the corpus-relative calibration; partly for
phrase segmentation and closure; **no** for a validated per-melody "quality" judge of symbolic melodies.

Sources are saved under this folder (`raw/`, `text/`, `cards/`, `fetch-log.jsonl`); slugs in square brackets.
"Verified" = read in the saved source or confirmed via `gh api` today. "Inferred" = from search snippets or
prior knowledge, not checked in a saved source.

## The one-paragraph answer

Our phrase checker re-implements, by hand, a subset of what two maintained Python libraries already ship:
**melody-features** (Whyatt & Harrison, Cambridge; pip, MIT, Python >= 3.10, last push 2026-12-16; 200+
features from FANTASTIC, MIDI Toolbox, jSymbolic2, IDyOM, SIMILE, partitura) [melody-features-readme,
whyatt-2026-computational-melody-features] and **AMADS** (Gotham, Dannenberg et al.; MIT, v1.4.0, last push
2026-12-11; ports MIDI Toolbox incl. LBDM boundaries, Narmour I-R with a *closure* indicator, Lerdahl melodic
attraction, Tenney-Polansky gestalt segmentation, FANTASTIC) [amads-readme, amads-boundary-py,
amads-narmour-py]. Our "calibrate against a real-song corpus" idea is FANTASTIC's "second-order /
corpus-based features" (how typical a melody's features are relative to a reference corpus), which is also the
feature family that predicted earworms and hooks [jakubowski-2017-earworm-landing, vanbalen-2015-hook-discovery].
The pop corpus we said we lacked exists: **POP909 with two human phrase-label files per song** (Dai, Zhang &
Dannenberg 2020; MIT) [dai-2020-pop-hierarchical-structure, pop909-struct-POP909-001-human_label1-txt].
The best-evidenced *computational* closure signal is IDyOM's information content and entropy (low surprise on
the phrase-final note, entropy rising after it), which runs today in Lisp (maintained, GPL) or a Python
re-implementation [idyom-readme, idyompy-readme, hansen-2021-boundary-ic-entropy]. What does not exist: a
symbolic-melody judge validated against per-piece human quality ratings. The one meta-evaluation found
(Armor) reports every objective metric below r = 0.3 with human judgments [armor-2021-meta-eval]; the
distribution metrics (mgeval, MusDr, FMD) compare sets of pieces, not one draft.

## Candidates

| Name | What it measures | Code | Licence | Last activity | Usable today | Validated against humans? | Maps to our piece |
|---|---|---|---|---|---|---|---|
| **melody-features** (Whyatt & Harrison 2026) | 200+ monophonic features: FANTASTIC (incl. corpus-relative m-type features), MIDI Toolbox (Narmour, melodic attraction, mobility, tessitura), jSymbolic2, IDyOM bridge, tonal tension, metre | github.com/dmwhyatt/melody-features, `pip install melody-features` | MIT (+Apache-2.0, CC-BY-SA-4.0 parts) | push 2026-12-16; 10 stars | **Yes** (MIDI input; IDyOM part needs SBCL, installs via its own script) | Paper validates by Essen style classification (98.7 % acc.), not against quality ratings [whyatt-2026-...] | Replaces most of `phrase_check.py` features; corpus-relative features replace our percentile calibration in `phrase_corpus.py` |
| **AMADS** | MIDI Toolbox ports in Python: LBDM `boundary`, Narmour I-R (registral direction/return, **closure**, intervallic difference, proximity, consonance), Lerdahl `melodic_attraction`, gestalt segmentation, key finding, syncopation, FANTASTIC | github.com/music-computing/amads | MIT | push 2026-12-11; 31 stars, v1.4.0, Py >= 3.10 | Yes, but README says "use at your own risk", much untested | Inherits MIDI Toolbox models' literature; package itself not validated | Narmour closure + melodic attraction = our "leaning notes resolve / leap recovery"; LBDM = missing segmentation check |
| **IDyOM** (Pearce) | Per-note information content (surprise) and entropy (uncertainty) from variable-order Markov models over viewpoints (pitch, interval, scale degree, duration, metre) | github.com/mtpearce/idyom | GPL-3.0 | push 2026-10-12; 74 stars | Yes, Common Lisp (SBCL + Quicklisp + SQLite) [idyom-readme] | Strongest record: predicts expectancy ratings, phrase-boundary perception (Hansen 2021, n = 38) [hansen-2021-...], cadence expectations (Sears et al., inferred from abstracts), beats Temperley's model on sung cloze (Morgan 2019, inferred, fetch failed) | Closure: IC of each line's last note, entropy after it; "doesn't know where it's going" = high mean IC/entropy |
| **IDyOMpy** (Marion 2024) | Python re-implementation of IDyOM (surprise, entropy, cross-validation) | github.com/GuiMarion/IDyOMpy | GPL-3.0 | push 2025-08-01; 51 stars | Yes (pip requirements, conda recommended) [idyompy-readme] | Published in J. Neurosci. Methods 2024 (EEG-oriented) | Same as IDyOM without Lisp |
| py2lispIDyOM | Python wrapper driving Lisp IDyOM | github.com/xinyiguan/py2lispIDyOM | MIT | push 2023-03-31; 14 stars | Used as dependency by melody-features; small, quiet | n/a | Bridge only |
| **LBDM** (Cambouropoulos) | Boundary strength from pitch interval, IOI and rest changes | AMADS `melody/boundary.py`; MIDI Toolbox `boundary` (Matlab) | MIT / MIDI Toolbox licence | see rows | Yes (AMADS) | Essen 1705 songs vs annotated phrase ends: F1 0.63 [pearce-2008-ismir-segmentation] | New check: do the melody's own boundaries fall at lyric line ends, or at every word ("collection of words") |
| **Grouper** (Temperley, Melisma) | Phrase segmentation from gaps, phrase-length preference, metrical parallelism | Melisma C code; old Rochester URL did not resolve today [temperley-melisma2-page failed] | Unknown | Old | Not easily | Essen: F1 0.66, best of the compared models [pearce-2008-...] | Same as LBDM |
| IDyOM segmentation | Boundary where IC peaks | via IDyOM | GPL | | Yes | Essen F1 0.58; a combined model beats each alone [pearce-2008-...]; ceiling across models ~0.60-0.66 [rodriguez-2013-segmentation-review] | Same as LBDM |
| GTTM analysers (Hamanaka: ATTA, deepGTTM-IV) | Grouping, metre, time-span reduction | No public repo found; papers only [hamanaka-2023-deepgttm-iv-record] | n/a | 2023 paper | **No** | 29/30 pieces correct time-span trees (own test set) | Not adoptable |
| Temperley probabilistic melody model | Pitch probability from range, proximity, key profile | Melisma (C), URL dead today; reimplemented in melody-features? (inferred: not listed) | Unknown | Old | Not readily | Below IDyOM on sung-continuation cloze (Morgan 2019, inferred) | Superseded by IDyOM |
| Narmour I-R codings | Five-principle implication-realization, incl. closure | AMADS `narmour.py`, melody-features `narmour.py`, MIDI Toolbox | MIT | active | Yes | Schellenberg-style simplifications fit expectancy ratings (inferred, prior knowledge) | Leap recovery, step approach, closure |
| Larson melodic forces | Gravity, magnetism, inertia | No code found | n/a | n/a | **No** | Production-experiment comparisons in the book (inferred) | Our "leaning notes resolve" rule |
| Margulis expectancy model | Stability, proximity, direction, mobility, tension | No code found | n/a | n/a | **No** | Her own studies (inferred) | Same |
| Lerdahl melodic attraction | Anchoring strength of each step | AMADS, melody-features | MIT | active | Yes | Indirect | Tendency-tone resolution |
| **FANTASTIC** (Müllensiefen 2009) | Summary features + m-type n-grams + **corpus-based second-order features** | Original R not found on GitHub; Python ports in melody-features and AMADS | MIT ports | active | Yes (ports) | Earworm vs matched non-earworm pop songs: corpus-typical global contour + atypical interval gradients predicted earworm status (Jakubowski 2017) [jakubowski-2017-earworm-landing]; hooks: conventionality + repetition (Van Balen 2015) [vanbalen-2015-hook-discovery] | Our percentile-vs-corpus calibration is exactly this; add repetition (m-type Yule's K, entropy) |
| MIDI Toolbox (Eerola & Toiviainen) | The original Matlab set of the above | github.com/miditoolbox/1.1 | NOASSERTION | 2020 | Matlab only | n/a | Superseded by AMADS/melody-features |
| jSymbolic2 | ~1,500 global features | github.com/DDMAL/jSymbolic2 | GPL (README) | push 2026-12-18 | Java; mostly genre features | Classification, not quality | Not needed (subset in melody-features) |
| music21 features | jSymbolic-style feature extractors in Python | github.com/cuthbertLab/music21 | BSD-3 | active | Yes (we already use music21) | no | Low-level only |
| **POP909 phrase labels** (Dai, Zhang & Dannenberg 2020) | 909 Chinese pop songs: melody, chords, key, **two human phrase/section label files** per song | github.com/Dsqvival/hierarchical-structure-analysis | MIT | 2022; 103 stars | Yes (text files) | Auto structure analysis 93 % vs human labels; phrase-end stats: V-I at phrase end 0.84-0.94 vs 0.47 elsewhere; phrase endings "mostly longer notes"; 1 at section ends, 3 at phrase starts [dai-2020-...] | Replaces / extends Essen + Bach yardstick in `phrase_corpus.py` with pop |
| Cadence detection GNNs (Karystinaios & Widmer) | PAC/IAC/HC detection in classical scores | github.com/manoskary/SMUG-Explain (MIT, 2025), MusGConv (Apache-2.0, 2024), analysisgnn (MIT, 2026-11) | MIT/Apache | active-ish, ~10-15 stars | Heavy (graph DL, classical polyphony) | F ~0.59 on joined corpus (inferred from search) [karystinaios-2022-cadence-gnn] | Overkill for lead sheets; our chord-at-line-end rule is adequate |
| mgeval (Yang & Lerch 2018) | Pitch/rhythm feature distributions, KL/overlap between generated set and reference set | github.com/RichardYang40148/mgeval | none | 2021 | Yes, old | Not per-piece | Set-level only: compare all drafts vs POP909 |
| MusDr (Wu & Yang 2020) | Pitch-class entropy, groove similarity, chord irregularity, structureness indicator (SI) | github.com/slSeanWU/MusDr | MIT | 2020 | Yes, old | Paper: AI vs human gaps, not ratings | SI for repetition structure (needs audio-like fitness scape) |
| MusPy metrics | pitch range, n-pitch classes, empty beat rate, scale consistency, groove | github.com/salu133445/muspy | MIT | 2026-03; 531 stars | Yes | No | Trivial descriptors |
| Frechet Music Distance (2024) | Fréchet distance between CLaMP/CLaMP2 embeddings of two sets | github.com/jryban/frechet-music-distance, pip | MIT | 2025-02 | Yes (ABC + MIDI input) | Authors' own listening test is small; paper lists "extensive subjective validation" as future work [fmd-2024] | Set-level; not a per-draft grade |
| CLaMP 3 | Cross-modal music/text embeddings (ABC, MIDI, audio) | github.com/sanderwood/clamp3 | MIT | 2025-05; 263 stars | Yes | Retrieval benchmarks, not quality | Possible similarity-to-reference judge; unvalidated for quality |
| SongEval / SongBench / TuneJury | Learned audio judges (already in our doc) | see `2026-12-20-song-grading` sources | SongEval CC BY-NC-SA | 2025-26 | Yes | SongEval ~0.91 vs its annotators | Audio of renders; not the spec |
| Lyric-to-melody rule constraints (Meng et al. 2026) | Five deterministic rules (format, lyric segmentation, monotony = repeated-pitch ratio, duration plausibility, vocal register) used to build DPO/KTO preference data | paper only [lyric-melody-rule-constraints-2026] | n/a | 2026-04 | Rules re-implementable | MOS improves after alignment | Same idea as `score_spec.py`; confirms rule checks as a floor, not a judge |
| ReLyMe (2022) | Lyric-melody relationship rules (tone, rhythm, structure) for Chinese | paper [relyme-2022] | | | Rules only | Subjective gains | `score_spec.py` lyric-fit rules |
| Armor (2021) | Meta-evaluation benchmark: objective metrics vs human judgments | paper [armor-2021-meta-eval] | | | Dataset | **All four metrics r < 0.3 vs humans** (verified in text) | Warns against trusting any feature as a judge |
| Memorability / recall studies | Janssen 2017 folk phrase variation; 2024 memorability dataset | [janssen-2017-folk-memorability, memorability-2024-dataset] | | | | Short, expected, early, small-interval phrases vary less; single features correlate weakly with memorability | "Hummable" question in our pack |
| LLM judges on ABC | ABC-Eval benchmark; GPT finding errors in symbolic annotations | [abc-eval-2025, fang-2025-llm-judge-symbolic] | | | | No agreement-with-human-quality study found | Don't use an LLM as the melody judge without our own validation |

## Validation against humans: what correlates, how much

- **Phrase boundaries (where a phrase ends):** best models reach F1 0.58-0.66 against an annotator on Essen
  (Grouper 0.66, LBDM 0.63, IDyOM 0.58, GPR2a 0.58) [pearce-2008-ismir-segmentation]; a review puts the
  ceiling across large corpora at 0.60-0.66 [rodriguez-2013-segmentation-review]. Verified.
- **Perceived boundaries in listening:** tones with high predictive uncertainty (IDyOM entropy) are heard as
  boundaries, beyond surprise alone [hansen-2021-boundary-ic-entropy]. Verified (abstract).
- **Closure:** stable melodic tone + stable chord at a cadence gives the highest expectancy ratings; dominant
  endings the lowest (Sears et al.; inferred from abstracts, PDFs blocked). Endings on the tonic rated higher
  (thesis, inferred). These support the rules we already have; they are textbook-consistent.
- **Expectation:** IDyOM beats Temperley's Gestalt model on a sung-continuation task (Morgan et al. 2019;
  inferred, fetch failed).
- **Catchiness / earworms:** corpus-relative (second-order) FANTASTIC features distinguish earworms from
  matched songs; conventionality and repetition predict hook salience. Verified at abstract level.
- **Generated-music metrics vs ratings:** r < 0.3 for all four metrics in Armor (verified); surveys repeat the
  "poor correlation" finding [survey-2025-music-gen-metrics].
- No source found that validates any symbolic feature set against *per-melody "is this good / finished"*
  ratings of the kind Kirill gives. That is a genuine gap, not something we missed building.

## Recommendation (ranked)

1. **Adopt melody-features as the feature layer, instead of extending our hand-coded features.** It is
   maintained, pip-installable, MIT, monophonic-melody-specific and already includes FANTASTIC corpus-relative
   features, Narmour, melodic attraction, tonal tension and an IDyOM bridge. Keep our phrase-ending code only
   for what it lacks: per-*line* checks tied to the lyric lines and the cadence chord from the spec. Input is
   MIDI, so export ABC via music21. (AMADS is the alternative/sibling: it has LBDM, which melody-features does
   not list; melody-features' README says it may migrate into AMADS.)
2. **Add IDyOM information content and entropy, per lyric line.** This is the best-evidenced model of
   "sounds finished" and "knows where it's going": low IC on the line's final note and an entropy rise just
   after it mark a heard boundary; uniformly high IC/entropy is a melody that wanders. Use IDyOMpy (pure
   Python, GPL) or Lisp IDyOM via melody-features; train the long-term model on Essen + POP909 melodies.
   Cheap to run, but GPL: fine for an internal tool.
3. **Recalibrate on POP909's human phrase labels instead of only Essen + Bach chorales.** It answers our own
   "Gaps" item (no pop corpus with phrase marks) and its published stats already back our rules for pop
   (V-I and longer notes at phrase ends, 1 at section ends) [dai-2020-...].
4. **Add a segmentation check we did not have: run LBDM (AMADS) and, ideally, IDyOM boundaries on each draft
   and compare their boundaries with the lyric line ends.** Kirill's "collection of words rather than phrases"
   is a prediction this test can make: strong boundaries inside lines (rests and long-short jumps at every
   word) and weak ones at line ends. Our checker assumes each lyric line *is* a phrase, so it cannot see this.
   Combined with our finding that drafts have 29-66 % short notes against 5 % in real songs, this is the most
   plausible measurable cause.
5. **Use set-level metrics only for batches:** mgeval-style distribution overlap or FMD (CLaMP2, ABC input)
   between all drafts of one generator and POP909 melodies, to rank generators; not to grade one song.
6. **Do not expect any of these to replace Kirill's ears.** Armor's r < 0.3 is the prior; our own checker's
   pass rate correlated -0.02 with 8 ratings. Validate whatever we adopt against pairwise preferences
   (more than 8 items) before letting it gate drafts. LLM-as-judge on ABC is unvalidated in the literature.

Not covered by this survey: `adherence.py` (pYIN + DTW render-vs-spec alignment); singing-transcription
and score-following tools (e.g. mir_eval melody metrics) would be the place to look.

## Verified vs inferred

Verified today: repo metadata (stars, licence, last push) for every repo in the table via `gh api`; contents
of melody-features README, pyproject and IDyOM bridge; AMADS module list and boundary/narmour sources;
IDyOM and IDyOMpy READMEs; Pearce 2008 F1 table; Armor r < 0.3; Dai 2020 phrase-end statistics; POP909
label file format (e.g. `i4A4B8A4...`, section letter + bar count); FMD's limited human validation; Hansen 2021
abstract; Whyatt 2026 abstract and Essen classification results; Meng 2026 rule list.
Inferred (search snippets or memory only): Sears closure-rating results, Morgan 2019 IDyOM-vs-Temperley
result, Karystinaios F ~0.59, Larson/Margulis having no code, Temperley Melisma availability, Schellenberg
I-R fits, whether melody-features includes LBDM (not in its module list).

## Failed fetches (logged in fetch-log.jsonl)

Durham earworm PDF (403; landing page saved instead), eScholarship and NSF copies of Morgan 2019 (403 /
timeout), McGill and CORE copies of Sears 2018/2020 (404 / 403), Massey closure thesis (timeout), Temperley
Melisma page (DNS), py2lispIDyOM README (404, wrong branch), hierarchical-structure-analysis README (404:
the repo has no README).
