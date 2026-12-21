# Task 7 report: licence audit and docs skeleton

Status: DONE. Commit 9966ee1 on phase-a (not pushed).

## Components and verdicts (commercial use of output)

| Component | Licence | Verdict | Default |
|---|---|---|---|
| ComfyUI | GPL-3.0 (output clause: output covered only if it is itself a covered work) | yes | yes |
| ACE-Step 1.5 turbo | MIT code and weights; card: "You can strictly use the generated music for commercial purposes"; Comfy-Org repack labelled Apache-2.0 | yes | yes |
| OpenUtau | MIT | yes | yes |
| Awata Weak v3 | README terms: "Commercial Use of Voicebank Allowed: Yes" | yes | candidate guide voice |
| Oktyabrina | README terms: "Commercial Use of Voicebank Allowed: Yes" | yes | candidate guide voice |
| CHiAKi | terms 2026-12-07: may "publish or sell" songs; "Use audio ... as a guide vocal ... and publish or sell the result"; credit required | yes (credit) | candidate guide voice |
| sfizz | BSD-2-Clause | yes | yes |
| Piano SFZ: Salamander Grand Piano V3 (identified from the old build code) | CC-BY 3.0 | yes (credit) | yes |
| Pianist Transformer | Apache-2.0 code and weights | yes | no (not wired) |
| Whisper (faster-whisper large-v3) | MIT code and weights (OpenAI README; Systran HF) | yes | yes |
| GigaAM v4 CTC | MIT code (also at pinned commit) and weights (HF v3/v4 pages) | yes | yes (ru) |
| Mel-band RoFormer vocals ckpt | separator MIT; author's HF model page MIT | yes | yes |
| Audiobox Aesthetics | CC-BY 4.0 code and weights | yes | yes |
| SongEval | README CC BY-NC-SA 4.0; LICENSE file says Apache-2.0 (conflict; stricter one followed) | no | no (opt-in, off) |
| YuE ABC tools (abc_tools.py @1116bea7) | Apache-2.0 | yes | yes |

Totals: 14 yes, 1 no, 0 unclear. Every default is "yes".

## Saved sources

- 43 fetches with `save_source.py` into `docs/research/licences/`: 42 succeeded, 1 failed.
- Failed: `https://huggingface.co/api/models/ASLP-lab/SongEval` (HTTP 401). Logged in fetch-log.jsonl and a card.
- `raw/` and `text/` added to .gitignore; committed: 43 cards, fetch-log.jsonl, notes.md (clauses quoted per component).
- One extra unsaved check: a `curl -w %{http_code}` status probe of the YuE abc_tools path (no content read) before saving it properly.

## Unclear / backlog (docs/backlog.md)

No output-use verdict is unclear. Side questions recorded with exact questions:
- Must our ComfyUI nodes (Phase B, `comfyui/`) be GPL-3.0 since they import ComfyUI modules, or can they stay Apache-2.0? Resolve before going public.
- Is audio-separator's downloaded `vocals_mel_band_roformer.ckpt` byte-identical to the author's MIT HF release?
- SongEval's README vs LICENSE conflict (only matters if it ever becomes default).
- Export sheet must write the CHiAKi guide-vocal credit and the Salamander piano credit.

## Files

- `THIRD_PARTY.md` (table with the brief's columns + credit lines)
- `README.md` (what it is, five steps, guide principle, status "under construction, private", GUIDE.md link, Apache-2.0 note)
- `docs/concepts.md` (score first, guide, cover controls, noised start, what the gates mean)
- `docs/decisions.md` (noised start K=2, cover strength 1.0, dry caption, best-of-8 ranked by gates, guide passes only control, gate thresholds, SongEval opt-in; self-contained, no links out)
- `docs/backlog.md` (new)
- `docs/research/licences/notes.md`, `cards/*.json`, `fetch-log.jsonl`
- `.gitignore` (licence raw/text)

## Checks

- Personal-data grep: one hit, the expected one: `tests/measure/test_optional_models.py:88` (literal "/home/" in the no-home-paths test).
- `uv run pytest -q`: 113 passed.

## Concerns

- Real names: THIRD_PARTY.md and notes.md contain the Salamander author's name inside the CC-BY credit line ("Piano: Salamander Grand Piano by Alexander Holm (CC-BY 3.0)"). CC-BY requires crediting the author, so I kept it; the constraint "no real person named" is meant for our own people, but the controller should confirm. I removed the roformer author's name from notes (HF handle remains in the URL). Third-party copyright lines are quoted (e.g. "StAkira", "karaokenerds").
- Versions: ComfyUI listed as v0.45.0 (from the local install's tag), OpenUtau/sfizz "built from source, pin in Phase B"; voicebank default undecided until the Phase B guide-voice choice.
- Awata Weak and Oktyabrina terms are one-line README statements with no licence file; the downloaded voicebank zips may carry their own readme terms, which I did not open.
- decisions.md numbers (kappa 0.78-0.86, recall 0.76-0.95, cover strength 0.7-1.0 "little difference", best-of-8) are summarised from the research topic index of the source project, not re-measured here.
- A stray empty directory named `~` (with `songs/` and `cache/` inside) sits in the repo root, probably created by a test or config default expanding "~" literally. Not tracked (empty dirs), but worth a look.

## Fix round 1 (commit d48aa21)

- Following the user's decision, the ComfyUI nodes (AceStepCoverControl, AceStepLyricCoverage) are documented as a separate `songfirst-comfyui` repo under GPL-3.0. The main repo uses ComfyUI's HTTP API only and stays Apache-2.0. This is reflected in the README licence section, in the new THIRD_PARTY.md row (GPL-3.0; commercial use of output: yes; obtained separately; default yes), in the concepts.md cover controls and in licence notes. The GPL question in the backlog is closed with "Decided (2026-12-21): …".
- README has the commercial-use statement: both of our licences allow commercial use, every default third-party part allows selling songs, non-commercial parts are opt-in and labelled, and unclear parts stay opt-in until confirmed. SongEval stays opt-in until its authors confirm which licence applies.
- README and concepts.md now mark compose, guide render, cover and export as planned (Phase B). The Phase B sentence now includes export, and the cover node text uses "will pass". The concepts.md ranking order now matches pick.py exactly.
- The Russian phonemizer that Awata Weak needs (Megageorgio/hhskt_ru_phonemizer): repo licence MIT, with its GitHub API page and LICENSE saved. It is added to notes, to the THIRD_PARTY Awata row and to the backlog. The open question is whether its release files (plugin, dictionaries) carry terms beyond MIT if Awata becomes the RU guide voice.
- Fetches: 4 more, 2 saved (gh-api and LICENSE) and 2 failed (404 for guessed LICENSE.txt and LICENSE.md; logged). Total: 47 fetches, 44 OK, 3 failed. The LICENSE was fetched again so its card shows the successful fetch; the 404 attempts had overwritten it because they used the same slug.
- Grep: same single expected hit (test_optional_models.py:88). pytest: 113 passed.
- New concern: `src/songfirst/doctor.py`'s fix hint still says to copy the `comfyui/<node>` folder "from this repository". Once the nodes move to songfirst-comfyui, that hint should point to the separate repo. I did not change the code because this was a docs-only task.
