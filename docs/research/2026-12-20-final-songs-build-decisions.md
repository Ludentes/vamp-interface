---
status: superseded
superseded_by: 2026-12-21-ace-steered-pipeline
topic: music-generation
---

# Final songs build: the decisions and why (2026-12-20)

Kirill asked, before going away: "Finish the full build (the full pipeline and final songs) based on your best
judgements. Document the decisions." This is the record. Each decision names the evidence and the alternatives
not taken. Verification steps: `docs/runbooks/music-final-songs-manual-verification.md`.

## What exists now

| Stage | Tool | Status | Evidence |
|---|---|---|---|
| Lyrics with stress | `data/song_spec/lyrics/umka.{ru,en}.txt` | done | — |
| Song spec drafting | staged composer process (`scripts/music_spec/staged.py`, `staged_run.py`, Kimi) or YuE2 | done | `2026-12-20-composing-process-handbook.md` |
| Draft grading | scorer + phrase checker (+ ReLyMe's rest-inside-a-word rule) | done | `2026-12-20-relyme-second-grader.md` |
| Human approval | blind sung pack + `approvals.json` | rated packs 1–2; pack 3 waiting | `exp_output/song_spec/listening/` |
| Score, accompaniment, performance | `scripts/music_symbolic/` (nocturne left hand, Pianist Transformer, phrase tempo map) | done | `2026-12-20-symbolic-production-build.md` |
| Vocal | OpenUtau + DiffSinger CHiAKi, headless harness | done | `2026-12-20-lyric-import-spike.md` |
| Piano audio | sfizz + Salamander | done | same |
| Mix, master, QC | `scripts/music_symbolic/` (−14 LUFS, own limiter, per-line Whisper, pitch, clicks, sync) | done | `exp_output/music_symbolic/report.md` |
| ACE route (comparison) | ACE-Step 1.5 turbo + our lyric-coverage node, best of N | done | `2026-12-20-ace-lyric-coverage.md` |

Final files: `exp_output/music_symbolic/finals/` (git-ignored audio; `README.md` and `CREDITS.md` committed).

## Decisions

**1. The final songs go through the symbolic route.** The lyric-import spike showed syllables land exactly
(0 of 51 wrong), the tempo map is followed exactly when sent by MIDI, and piano and vocal stay within detector
noise. Every note is the approved draft's note. The audio routes (ACE-Step, YuE2) write their own melody, skipped
lines and gave clicks and a harsh voice in the shard run. *Not taken:* ACE "lego" (vocal over our backing; 1 usable
take in 10 per its own tracker), YuE2 rendering of the drafts (no control over syllable placement).

**2. The voice is CHiAKi itself, with no RVC.** CHiAKi is licensed for commercial works and RVC conversion
(credit "Vocal: CHiAKi (DiffSinger)"). Our only RVC voice, Sayano.pth, has no licence and is internal-test only;
RVC was the main source of the harsh, metallic sound in the shard songs; the RVC A/B round is not rated. RVC
stays an optional stage once a licensed target voice exists.

**3. The finals are the approved drafts with the best ratings**: YuE2 `ru_s5` (4.9) and `en_s5` (4.6). The first
clean staged drafts, `ru_S3` and `en_S2`, are rendered as **candidates**: they pass every check but nobody has
heard them yet (blind pack 3 is waiting). An unrated draft does not become a final on scores alone, because
the scorer's correlation with Kirill's ratings is weak (n = 8).

**4. Staged drafting got two rounds of fixes before producing the candidates.** Rhythm variety (at most 4 equal
note lengths in a row; ru_S1 had 7–11 and scored 0.48 on rhythm, ru_S2 0.84) and stage-to-stage consistency (the
rhythm must leave the skeleton singable, meet the scorer's 0.15 s syllable gate and end lines on a held note or a
breath). Each fix came from a real failed draft and is a regression test.

**5. ReLyMe is not a second grader** (no relation to the ratings, conflicts with our stress rules); its
rest-inside-a-word rule is kept. **ACE's lyric-coverage score is adopted** for best-of-N on the ACE route
(Spearman 0.70–0.86 with Whisper per song).

**6. Production choices inside the symbolic build** (full reasons in `exp_output/music_symbolic/report.md`):
transpose by the smallest shift into CHiAKi's range (MIDI 48–77); render the whole draft, with a 2-bar intro or
outro only when the voice would start or end abruptly; deterministic nocturne left hand, never doubling the melody;
a phrase-level tempo map (Pianist Transformer's shape, smoothed, with a ritardando at line ends), because its raw
per-eighth map jittered 23–27 % between neighbouring eighths; the vocal 6 LU over the piano (3 LU made Whisper
lose the words); our own look-ahead limiter after the review found pedalboard's over-limiting by 3 dB.

**7. QC gates were set from measurement, not wished for.** Russian Whisper word error sits at 0.74–0.92 on sung
CHiAKi whatever the model, key or breath setting, so word error is reported, not gated; the gates catch gross
failures (mean character error ≤ 0.6, no line over 0.85, at most 2 hallucinated lines) plus a Whisper-free pitch
check.

## The main open problem: diction

Measured with one method for every song (Whisper large-v3-turbo on 8 s windows, hallucinated windows dropped;
`exp_output/music_symbolic/probes/intelligibility_baseline.py`, three runs kept):

| Song | English word recall | Russian |
|---|---|---|
| ACE best of 16 (its own melody) | **0.80** | 0.54, but 12 windows dropped |
| Symbolic final (`en_s5` / `ru_s5`) | 0.43 | 0.02, 14 windows dropped |
| Symbolic candidate (`en_S2` / `ru_S3`) | 0.40 | 0.06, 12 windows dropped |

English is clear: CHiAKi sings the exact melody at about half ACE's intelligibility. Russian cannot be measured
this way (Whisper hallucinates subtitle credits on most Russian windows, ACE included); the build's per-line QC on
score-aligned clips gives Russian character error 0.34–0.47. **A listen decides**; the ACE references sit next to
the finals for that comparison.

The levers, in order of cost:
1. Phoneme hints for the specific unclear words (the pipeline already supports overrides; 4–6 per song now).
2. Another score-driven singer for English: SoulX-Singer (Apache-2.0, zero-shot timbre, English only).
3. The "reverse variant" from the ACE review: the symbolic vocal as the melody guide (cover codes), so ACE sings
   our melody with its own diction. ComfyUI exposes none of the cover/lego paths; it needs our own node or upstream
   ACE-Step on this PC.
4. RVC over CHiAKi with a licensed voice (timbre, not diction).

## Waiting on Kirill

- Listen to the four songs and the two ACE references (runbook steps 1–2): diction, balance, rubato.
- Rate blind pack 3 (`staged-sung-2026-12-20`): decides whether staged drafts can become finals.
- RVC A/B round 1 is still unrated; it matters only once a licensed target voice exists.
