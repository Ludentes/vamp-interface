# Electro-swing song: acceptance run (after the English and Russian guide fixes)

Status: started 2026-12-21 (Kirill: "Start the plan"). Compose stage runs now (no GPU); guide render waits for the EN/RU guide-fix results. Ruling on the open question: this run keeps to the voice the fixes pick; other guide-voice routes stay in the backlog.

Scope note (Kirill, 2026-12-21): electro-swing and jazz cannot really be built before the fundamentals (chromatic
harmony, weak-beat genres, meters) are composer tools. This run finishes as a baseline and probe; the genre is rebuilt
on the fundamentals (`docs/research/2026-12-21-composer-fundamentals-audit.md`, backlog *Fundamentals first*).

Goal: the main v3 song as electro-swing, in English and Russian, ready to listen to next to a plain-ACE baseline. This happens in vamp-interface and is not part of the public repo.

## Starts when
- The English pitch-model run (P1) and the Russian pitch fix are both back and folded in.
- From their results we fix the guide voice settings: pitch model on or off, expression level, vibrato.
- The GPU is free.

## Compose
- Draft the main v3 lyrics (EN and RU) with the staged composer under `electro_swing` at about 122 bpm.
- Each draft must pass every electro-swing stage check and the score_spec gates, including the pushes gate.
- The old common-practice drafts must still check out exactly as before; that snapshot stays unchanged.
- Up to 3 composer attempts per language; keep the best passing one.

Compose stage done (43d03bd, 8635a50; report `exp_output/electro_swing/acceptance/report.md`): es_en_a1 and es_ru_a1
(Gm, 122 bpm, one shared melody) pass every electro_swing validator and score_spec gate incl. G6_pushes (16/92 EN,
12/81 RU, all in verses, each an eighth = 246 ms early and held over a kicked beat); es_en_a2 (Cm, higher chorus)
kept as an alternative. The default build transposes to Em (A3–A4), below where ACE sings this voice (about F#4):
the render stage sets the tessitura from the guide-fix results and rebuilds from `score`. Snapshot unchanged.

## Render the guide
- Render with OpenUtau using the fixed voice settings, the electro accompaniment (`--acc electro`) and straight timing.
- Probe it: tempo 115–130 bpm, drums sitting under the vocal, pushed syllables placed where the score puts them.

## Timing spike (one question: does ACE swing and keep our pushes from a straight guide?)
- Arm 1: plain ACE with the electro-swing caption, no guide.
- Arm 2: a cover of the straight guide.
- Arm 3: a cover of a guide with offbeat eighths delayed to a 1.5 ratio (a throwaway retime).
- Measure each arm's swing ratio and where the pushed syllables land. Decide whether swing gets rendered into the guide or left to the caption.

## Covers
- Noised start K=2, cover strength 1.0, the electro_swing caption, 8 seeds per language, using the spike's chosen guide.
- Score with the harness (melody, words, ringing, echo, buzz), the pitch-movement and guide-copy probes, and a push-kept check.
- Rank with picks.py.

## Deliver
- Pass bar: kappa at least 0.5 and the recall gates.
- MP3 set: the top 3 picks per language plus the plain-ACE baseline, with a README saying how each was made.
- Dated research doc, topic index, changelog, backlog update; archive in `exp_output/electro_swing/`; no audio in git.
- About half a day, mostly GPU. One agent, with its own archive, progress file and report.

## Open for you
- Whether to also try the other guide-voice routes here (voice conversion, ACE as its own guide), or keep this run to the voice the fixes pick.
