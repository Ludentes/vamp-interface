---
status: live
topic: music-generation
---

# Builder check: music repo design (2026-12-21)

A builder's read of `2026-12-21-music-repo-design.md`, done against the code it names. The questions are the ones a
builder would still need answered before planning the port, because a wrong guess would change the plan. Most
important first. Points that the design leaves to the builder, and points a builder can decide alone (picking
between the three `picks.py` copies, which all use the same ranking rule; the ComfyUI pin; fixture curation), are
left out.

## Which languages ship in the first release, and at what point is the code frozen for the port?

The design is silent on language. The Umka example exists in EN and RU, and GigaAM is listed for Russian. But the RU
path is still moving. `docs/music-backlog.md` has "RU guides with the pitch model" marked in progress, with three
candidate fixes. `scripts/music_symbolic/voice.py` and its test have uncommitted changes. The RU-specific gates (RU
recall, start level) are marked provisional. On top of that, the noised-guide start and the G4 guide height were
tuned on RU takes from the last day.

Why it matters: an EN-only first release drops GigaAM, the RU phonemizer and stress handling, the RU gates and half
the example. It also lets the port start now. EN+RU means either waiting for the RU fix to land or porting a target
that is still moving, because the design says vamp-interface stops holding the code. Then every RU change after the
cut has to be ported twice or made in the new repo. The plan's order and its start date both depend on this answer.

## If Awata's terms don't allow it, is CHiAKi an acceptable default guide voice, even though the tuning was measured on Awata?

`scripts/music_symbolic/guide.py` builds the guide from "the build's dry Awata vocal stem (Awata Weak v3)". Yet
`voice.py` defaults to `CHiAKi v1.8.1`, and its comments describe CHiAKi-specific fixes. The design clears only
CHiAKi. The settings that keep the tune (guide height, cover strength, noised-start step, voice curves) and the
results in the research docs come from Awata guides, at least on the cover path.

Why it matters: if the default must be CHiAKi, the plan needs a re-tuning and re-measurement pass on CHiAKi guides
before anything goes into GUIDE.md, plus GPU time and listening. The quality claims in the README can't be carried
over. If Awata is cleared, or the first release may wait for that answer, the port just carries the settings over.
So the answer decides whether the plan has a tuning phase.

## What use must the defaults allow: personal, non-commercial song-making, or releasing and selling the songs?

The publication gate says "every default model and asset allows this use", but "this use" is never defined. It
already bites in one place: `scripts/music_eval/aesthetics.py` notes that SongEval is CC BY-NC-SA, and SongEval feeds
the scoring. The same question decides the voicebank (CHiAKi is cleared for selling; the others are unknown), the
piano SFZ and the ACE-Step and Pianist Transformer weights.

Why it matters: under a "commercial use allowed" bar, SongEval cannot be a default gate. The ranking, the gate table
in GUIDE.md and the `doctor` "minimal run" set all change. Under a non-commercial bar, the defaults can stay as they
are, and THIRD_PARTY.md just records the restriction. This answer changes which models count as default, not only
what gets documented.

## Can the Umka song ship as the public example?

`examples/umka/` is the bundled first song and the source of the regression-snapshot fixtures. Its lyrics describe a
specific museum or organization ("Umka keeps the light for you", exhibits, night updates) and name a person
("Даша за роялем"). The design's gate says no real person may be named in songs or files.

Why it matters: if Umka is a real client or brand, or Dasha is a real person, the plan needs a new neutral example.
That means composing it, rendering it, picking takes, putting the audio in a release and re-basing the snapshot, so
the GUIDE.md walkthrough timings and outputs change too. If Umka is fine (with or without a name change), it is a
copy plus a scrub.

## Once `scripts/music_*` is deleted from vamp-interface, may the archived experiment scripts stop running?

Many scripts under `exp_output/*/scripts/` (all five `run_cover.py` copies, `final_v3/scripts/*`, the `picks.py`
copies) import `scripts.music_*` or each other by repo path. The style-regression snapshot also reads git-tracked
artifacts under `exp_output/song_spec/staged` and `exp_output/final_v3/staged`. The design deletes the scripts and
switches to an editable install of `songfirst`, which uses different module paths.

Why it matters: if the archive must stay re-runnable, the plan needs a compatibility shim (`scripts/music_*`
re-exporting from `songfirst`) or rewrites of the archive scripts, and the snapshot inputs have to be copied as
fixtures, not referenced. If it is fine for the archive to be read-only history, deletion is one commit with a
pointer. That changes the vamp-interface side of the plan from one task to several.
