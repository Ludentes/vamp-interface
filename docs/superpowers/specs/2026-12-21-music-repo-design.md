---
status: live
topic: music-generation
---

# Publishing the score-first song pipeline as its own repository

Classification: **architectural**. It creates a new project and moves the music code out of vamp-interface, so there
is no existing flow to change.

## Decisions from Kirill (2026-12-21)

- **Audience: makers who run it end to end.** Someone with a suitable GPU follows a step-by-step guide and turns
  their own lyrics into a finished song. Every step must work on a machine that is not ours.
- **Hosting: GitHub, private until ready.** It goes public only after the guide has been run end to end on a clean
  machine.
- **LLM: any OpenAI-compatible API.** The composer's planning stages take a base URL, key and model. Kimi,
  OpenRouter or a local Ollama model all fit. The guide names one tested default.

## Builder check, settled (2026-12-21)

The builder check (`2026-12-21-music-repo-builder-check.md`) asked five questions. Kirill answered three:

- **Use bar: makers may sell their songs.** Every default model, voicebank, sample set and weight must allow
  commercial use of the output. Non-commercial pieces become opt-in extras, and `doctor` labels them so. SongEval
  (CC BY-NC-SA) is therefore off by default. The ranking and the guide's gate table must work without it.
- **Default guide voice: chosen after the guide-voice work settles.** The work covers the pitch model, voice
  conversion and a better singer. The cover settings (guide height, K, cover strength) are re-tuned on whichever voice
  wins, and only then is the guide written. Awata's and Oktyabrina's terms are checked in the meantime.
- **Languages: English and Russian, ported after the fixes.** The scaffolding, docs, the LLM client, `doctor` and
  the measurement harness can start now. The composer, render and cover code is ported once the Russian pitch-model
  fix and the guide-voice choice have landed, so nothing is fixed twice.

Settled as my call:

- **Archived experiment scripts in vamp-interface may stop running** once `scripts/music_*` is removed. They import
  it by repo path. The research docs stay readable. The inputs the style-regression snapshot reads
  (`exp_output/song_spec/staged`, `exp_output/final_v3/staged`) are copied into the new repo as test fixtures.
- **The example song** (Kirill, 2026-12-21): **no Umka in the public repository**, not as the example and not
  mentioned anywhere: files, docs, tests, fixtures, commit messages. Phase B composes a new, neutral example song with
  original lyrics, through the pipeline itself. Fixtures copied from vamp-interface are rewritten or regenerated so they
  carry no Umka text. `docs/decisions.md` is self-contained and does not link to vamp-interface research docs, which
  mention it; nor does the README.
- **The LLM client is new code.** Today the composer shells out to the `kimi-delegate` CLI, so `llm.py` replaces
  `ask_kimi` behind the same function signature.
- **ComfyUI is pinned** to a tested commit, because the cover node uses ComfyUI internals. The canonical cover runner
  is the English/Russian `run_cover.py`, with the port and input folder made settings. The ranking rule is the shared
  `picks.py`.

## Licensing (Kirill, 2026-12-21)

- **The ComfyUI nodes live apart from the main product.** `ace_cover_control` and `ace_lyric_coverage` run inside
  ComfyUI (GPL-3.0), so they ship as their own repository, `songfirst-comfyui`, under GPL-3.0. The main `songfirst`
  repository talks to ComfyUI only over its HTTP API and stays Apache-2.0. The `comfyui/` folder in the layout
  below becomes a pointer plus the workflow JSON.
- **Allow commercial use wherever we can.** Our own code is Apache-2.0 (main) and GPL-3.0 (nodes); both allow
  commercial use. Every default third-party part must allow selling the songs. A part that doesn't stays opt-in and
  labelled. A part whose terms are unclear (e.g. SongEval: README says CC BY-NC-SA, LICENSE file says Apache-2.0)
  stays opt-in until its authors confirm.

## What the pipeline is, for a maker

Lyrics and an idea go in, and a finished song comes out. The song follows a melody we wrote, not one the generator
invented.

1. **Compose:** an LLM drafts the song in stages (plan, harmony, skeleton, rhythm, surface), and our validators
   check every stage against a style profile. The output is a lead sheet and MIDI.
2. **Render the guide:** OpenUtau sings the melody with a DiffSinger voicebank over a simple accompaniment. This is
   the *guide*.
3. **Cover:** ACE-Step 1.5 in ComfyUI makes the final song from the guide. Our cover node passes it the melody codes,
   and the noised-guide start keeps our tune. The caption sets the sound, and the lyrics set the words.
4. **Measure and pick:** the harness scores every take: melody kept, words heard, metallic ring, echo, closeness to
   the guide voice. It then ranks the takes. You listen to the top picks.
5. **Export:** MP3s plus a short sheet saying how each one was made.

## Approaches considered

- **A fresh repository with curated code** (chosen). Copy the maintained code, restructure it into one package, and
  make one clean first commit. The research history stays in vamp-interface and is not linked. The history is clean
  from day one, so making it public later is safe.
- **Extracting with history** (`git filter-repo` on the music paths). This keeps the git history, but it also
  carries every experiment path, listener note and machine-specific path ever committed. All of that would need
  auditing before the repository goes public. Rejected.
- **Keeping it in vamp-interface** and publishing a subtree. Makers would land in a face-generation research repo.
  Rejected.

## Repository layout

Working name `songfirst` (my call; renaming it is cheap until it goes public).

```
songfirst/
  README.md              what it is, listen first, how it works in one picture, quickstart, links
  GUIDE.md               step by step: install, first song, your own song
  docs/
    concepts.md          score first, guide, cover controls, noised start, what the gates mean
    styles.md            style profiles (common practice, electro-swing) and how to add one
    troubleshooting.md   known failures and fixes (ringing, lost lines, synthetic voice, low notes)
    hardware.md          GPU/VRAM, disk, timings per step
    decisions.md         curated why-we-did-it, self-contained
  THIRD_PARTY.md         every external model, tool and asset: licence, source, what we use it for
  LICENSE                Apache-2.0 (my call; it fits the vendored YuE ABC tools)
  pyproject.toml         uv project, Python 3.12, one locked environment
  src/songfirst/
    compose/             from scripts/music_spec (staged composer, validators, styles, spec, scoring)
    render/              from scripts/music_symbolic (OpenUtau, accompaniment, drums, sfizz, mix, guide)
    render/ou_headless/  the C# headless OpenUtau driver
    cover/               the cover runner, from exp_output/*/scripts/run_cover.py, as a module
    measure/             from scripts/music_eval (harness, gates, probes: pitch motion, guide leak, register)
    pick.py              ranking (picks.py)
    llm.py               OpenAI-compatible client
    cli.py               the `songfirst` command
  comfyui/
    ace_cover_control/   our cover node
    ace_lyric_coverage/  the AAS node
    workflows/           the exact workflow the cover runner sends, for reading in the UI
  setup/                 install scripts and `songfirst doctor`
  examples/<song>/       a neutral original example: lyrics, lead sheets, song.toml; audio as Release assets
  tests/                 ported unit tests (CPU only)
```

## The command line

One command with subcommands, driven by a per-song `song.toml`. The file holds the lyrics file, language, style, the
voice, the guide height, the caption, seeds and K.

- `songfirst doctor`: checks every dependency and model, and says exactly what is missing and how to get it.
- `songfirst compose song.toml`
- `songfirst render song.toml`: builds the guide.
- `songfirst cover song.toml`: needs ComfyUI running. Starts it if `--start-comfy` is given.
- `songfirst score song.toml`, then `songfirst pick song.toml`.
- `songfirst export song.toml`: writes the MP3s and the how-it-was-made sheet.
- `songfirst all song.toml`: runs the steps in order and resumes where it stopped.

Every step writes into `songs/<name>/<step>/` and skips work that is already done. A crash or a stopped run resumes
from there.

## Dependencies and setup

Each one is downloaded by a setup script or the maker, never vendored. Licences are checked and recorded in
`THIRD_PARTY.md` before the repository goes public.

- **ComfyUI** with the ACE-Step 1.5 turbo checkpoint, and our two nodes copied or symlinked into `custom_nodes`.
- **OpenUtau**, built headless (needs the .NET SDK), plus one DiffSinger voicebank.
  - The voicebank's terms decide whether it can be the default. CHiAKi's terms allow making and selling works.
    Awata's and Oktyabrina's terms are to be checked.
  - The maker downloads the voicebank and accepts its terms. A setup script places it.
- **sfizz** and a piano SFZ with a licence that allows this use.
- **Accompaniment models:** Pianist Transformer.
- **Scoring models:** Whisper, GigaAM (Russian), the vocal separation model, SongEval, Audiobox Aesthetics. Each is
  optional for a minimal run: `doctor` marks which gates switch off without it.
- **LLM:** set `SONGFIRST_LLM_BASE_URL`, `SONGFIRST_LLM_API_KEY` and `SONGFIRST_LLM_MODEL`. The guide gives the
  tested default and one free local option.

Linux with an NVIDIA GPU is the supported platform for the first release. Windows and macOS are out of scope until
asked for.

## Guide (GUIDE.md) outline

1. What you need: GPU and VRAM, disk, time per song, accounts.
2. Install, step by step with copy-paste commands. `songfirst doctor` is green at the end.
3. Your first song: the bundled example, end to end, with what each step prints and how long it takes.
4. Listening and picking: what the gate table means, and which failures to trust.
5. Your own song: writing lyrics, choosing a style, guide height and voice, the caption.
6. When it goes wrong: links into troubleshooting.

Every command in the guide is run on the clean-machine test before release.

## Development home

Ruling: the new repository becomes the home of the music code. vamp-interface keeps its research docs and
experiment archives, and installs `songfirst` in editable mode for new experiments. The scripts under
`scripts/music_*` are deleted there, with a pointer to the new repository.
- Why: one copy of the code; experiments use the same code makers get.
- Cost if wrong: if research needs fast hacks, they go into a branch of the new repository instead of a local
  script.

## Publication gate (private → public)

- The clean-machine run passes: a fresh Linux user or container, following GUIDE.md word for word, makes the
  example song.
- `THIRD_PARTY.md` is complete, and every default model and asset allows this use.
- No mention of Umka anywhere (`grep -rni "umka\|умка"` over files and history is empty).
- A scan finds no personal names, emails, absolute home paths, listener notes or keys. No real person is named in
  songs or files.
- CI is green: unit tests on CPU through GitHub Actions.
- No audio in git. Example audio is attached to a GitHub Release.

## Testing

- The ported unit tests run on CPU in CI.
- `songfirst doctor` has its own tests, with missing tools faked.
- An end-to-end smoke test (`songfirst all examples/<song>/song.toml --quick`: 1 seed, short excerpt) is run by hand
  on a GPU before each release. It is not in CI.
- The common-practice regression snapshot moves with the composer and must stay identical through the port.

## Error handling

- Every step checks its inputs and the tools it needs first, and fails with a plain sentence naming the missing
  piece and the fix.
- A long step (renders, ACE takes, harness) is resumable. Partial outputs are written under a temporary name and
  renamed when done.
- An LLM call that fails or is rate-limited retries with backoff, then stops with the stage name, so `compose`
  resumes from that stage.

## Out of scope for the first release

Training (LoRAs), voice conversion, the symbolic-only production route, Windows/macOS, a GUI, hosted inference.
