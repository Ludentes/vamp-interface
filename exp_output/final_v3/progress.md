# final_v3: final Umka songs on the v3 / v3b lyrics (EN + RU), ACE-Step 1.5 steered by our score

Append-only log.

- **2026-12-21 setup.** Read lyrics_v3, ace_pauses (+ follow-up), ace_cover, ru_diction, ace_stress progress (not
  final yet), music_eval report v1.4 (gates: EN recall >= 0.70, RU >= 0.55 provisional, kappa >= 0.5, gap <= 8 s,
  dead air <= 2 s, first vocal <= 15 s, start level >= -4 dB provisional, decay/late <= 400 ms, ringing <= 12 dB;
  seed noise floor recall sd 0.08-0.20, start 1.3-3.3 dB). Archive dirs created.
- **Validator probe** (`scripts/probe_facts.py`, `logs/probe_facts.out`): every line fits 2 bars; hook lines fit 1.
  Gaps found for 24-line songs:
  1. `staged.assemble` writes, for each section block, the chords of *every* line with that section name, so the
     second and third chorus blocks list all 12 chorus lines' chords and `compose.build` shifts the chords of
     everything after the first chorus (compose concatenates `chords:` lines).
  2. `validate_plan` forces every same-section line with a similar stress pattern into one melody group, so a
     4-line iambic verse can only be A A' A A' (all 8 verse lines one melody). Fine for 2-line songs, monotone for
     24 lines.
  3. `staged_run` hard-codes the lyric path and a SONG description that names a person and says "verse 1 and
     chorus"; drafts go to `drafts/staged/`.
- **Code + tests.** `staged.py` (assemble per-block chords; parallel lines share with >= 1 partner),
  `staged_run.py` (`--lyrics`, `--song`, `--drafts-dir`, `--out-dir`, `--reuse`); tests
  `tests/music_spec/test_staged_v3.py` (10). Archive scripts `ace_common.py` (captions, lyric conversion via
  `scripts/music_spec/ace_lyrics.py`, duration rule with 1-bar hook lines: v3 189 s = old rule, v3b 167 s),
  `run_ace.py` (plain + cover driver), `render_guides.py`, `score_takes.py`; tests
  `tests/music_spec/test_final_v3_ace.py` (8). Review round 1 folded in (`review/findings.md`): 1 High (cover tag
  collision on timbre refs) fixed with a regression test, 2 Low fixed.
- **Composer** running: 2 EN candidates per version + 1 independent RU per version (`staged/`, `scripts/compose.sh`).
- **ComfyUI** `ace-final-v3.service` on :8199 (started by me). Plain sweep running (`scripts/sweep_plain.sh`):
  ~10 s per 189 s take.
- **Drafts round 1** (`results/score_spec_r1.json`, `phrase_check_r1.json`): v3_en_c1, v3_en_c2, v3b_en_c2, v3b_ru_c1
  passed every stage and the score_spec gates (v3b_en_c1 stalled at skeleton twice). Phrase check: v3_en_c1 0/24
  flagged; v3_en_c2 0/24 but an open last note; v3b drafts flag every 1-bar hook line as a fragment (6/24, and
  v3b_en_c2 also its 9-syllable lines at 1.62 bars: 13/24).
- **Bug found: `staged.ending()`** tested `end_punct in ".!;"`, which is True for a line with no punctuation, so an
  unpunctuated mid-section line counted as closing. EN and RU punctuate lines differently, so this alone blocked an
  EN melody from validating on the RU text (24 plan violations). Fixed + regression test
  (`test_a_line_without_punctuation_stays_open`). Under the fixed rule every round-1 draft fails the plan check
  (3-23 violations, same in both languages) and nothing else; re-run through `--reuse` so the composer repairs the
  plan and keeps whatever still validates (`*f` runs). Old-rule reuse run v3_ru_r1 killed (kept as
  `staged/v3_ru_r1_killed_oldending*`).
- **Cross-language check (fixed rules)**: v3_en_c1's harmony/skeleton/surface pass the RU text; only the rhythm fails
  on 10 RU lines (stress placement). So one melody can serve both languages with per-line rhythm repairs.
- **First guide** `guides/v3_en_c1` (pre-fix draft, smoke only): Awata build `builds/v3_en_c1`, Eb -> F (-10),
  vocal median 64 (E4), first note 7.0 s, 194.7 s.
- **Drafts round 2** (fixed rules, `results/check_drafts_r2.out`, `score_spec_r2.json`, `phrase_check_r2.json`,
  `stress_check_r2.out`): every `*f` draft passes all stages, the score_spec gates; v3 drafts 0/24 phrase flags
  (v3_en_c2f open last note); v3b drafts flag only the 1-bar hook lines (6/24) except v3b_en_c2f (13) and
  v3b_ru_r1f (16). Shared melody: v3b_en_r1f / v3b_ru_c1f same harmony and all 24 pitch lines (18 rhythms equal);
  v3b_en_c2f / v3b_ru_r1f 21 pitch lines. v3: EN-derived RU runs (`v3_ru_s1` from v3_en_c1f, `v3_ru_s2` from
  v3_en_c2f) running; an EN melody fails the RU text only in rhythm (4-10 lines).
- **Guides building**: v3_en_c1f, v3b_en_r1f, v3b_ru_c1f, v3_ru_c1f (Awata, flat tempo, E4 median).
- **Plain ACE sweep done + scored** (`results/cells.md`, `results/takes.md`): 80 takes; 1 of 80 passes all quality
  gates (v3b_en dry_low s105, but it skips a line). Recall is high (EN 0.77-0.88, RU 0.72-0.86 median per cell), the
  failures are the opening: first vocal 15-25 s and start level -6 to -10 dB on the 24-line songs. Best cells grown
  to 16 seeds (`scripts/grow_plain.sh`).
- **Guides**: perform stage skipped in `build_guide.sh` (CPU contention made it 15+ min; with flat tempo and a
  synthetic accompaniment the performed piano is unused). Built v3_ru_s1 (F major), v3b_en_r1f, v3b_ru_c1f (G major),
  all median E4, first note 7.0 s (v3) / 3.6 s (v3b). v3_ru_c1f cannot build (3/4; the build supports 4/4 only):
  dropped. Awata g2p disagreed with our marks on уже (v3), темно, касанье, звонок (v3b); the build's '+' overrides
  were applied to all of them (`builds/*/logs/vocal.json`).
- **EN cover sweep** (guide v3_en_c1 = v3_en_c1f, same lead): recall 0.87-0.91, first vocal 7.5 s, gap ~3 s, start
  -3.9 to -4.4 dB; but **melody kappa 0.19-0.44** (pitch acc. 0.42-0.57, below the 0.6-0.75 of the smoke) and
  **ringing 13.7-16.4 dB** (gate 12; plain ACE 8-10; the guide itself 11.1). Timbre reference (ACE s115 vocal)
  does not fix ringing (13.7) and lowers kappa (0.19). Testing: accompaniment build/none, and vibrato on the guide
  vocal (hypothesis: ACE copies the synthetic voice's steady pitch).
- **Guide-variant tests on v3_en (cs 1.0, capA_dry, seeds 1-4)**: accompaniment build piano kappa 0.44 ring 15.0;
  no accompaniment 0.36 / 14.2; vibrato 30 c 0.28 / 13.6; vibrato 50 c 0.25 / 11.6; **guide tessitura G4 (t67)
  kappa 0.67, ringing 10.5 (passes)**, but later first vocal (8-30 s), start -8 dB, and skipped lines (1-8). Reading:
  ACE sings this voice near F#4-G4 whatever the guide; an E4 guide makes it re-pitch (kappa falls) and ring.
  Building t67 guides for the other three songs and t66 for v3_en.
- **Round 2 (G4 guides)**: t67 guides for all four songs, t66 for v3_en (`sweep_t67.sh`). EN v3: t67 kappa
  0.58-0.67 median, ringing ~10 (passes), but some seeds drop the opening lines; t66 kappa 0.46, ringing 8.6, start
  -4.5. v3b_en: t67 ringing 11 (passes), kappa falls to 0.26-0.29 (the E4 guide had 0.39-0.43). RU, both versions:
  t67 is worse everywhere (recall 0.47-0.62, gaps 17-28 s / first vocal 17-20 s). RU covers keep kappa 0.14-0.32
  on any guide.
- **Review round 2** (`review/findings_r2.md`): 4 Medium, 10 Low, no High. Fixed: breath notes in the guide score
  MIDI (`render_guides.sung_notes`; existing guides kept, `sung_score.py` wrote breath-free score MIDIs and the cover
  picks were re-scored with them), `tables.py` ranks per song + mode, `score_loop.sh` no endless retry, `--acc`
  validated.
- **Ranking rule refined**: no take passes every quality gate, so `tables.py` ranks by number of failed validated
  gates, then content, then number of failed provisional gates, then dit, then recall.
- **Picks + delivery**: `results/picks.json`, `results/picks_vs_old.md`; finals copied
  (`exp_output/music_symbolic/finals/umka_v3*_*.flac`); blind pack `exp_output/song_spec/listening/final-v3-2026-12-21/`
  (14 files incl. 2 anchors; key in `_keys/final-v3-2026-12-21.json`).
- **Wrap-up**: report.md, finals README section, runbook `docs/runbooks/music-final-songs-v3-verification.md`; tests 128 passed / 3 skipped; ComfyUI ace-final-v3 (:8199) stopped; no jobs left running.
