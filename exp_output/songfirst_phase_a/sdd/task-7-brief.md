### Task 7: Licence audit and docs skeleton

**Files:**
- Modify: `THIRD_PARTY.md`, `README.md`, `docs/concepts.md`, `docs/decisions.md`
- Create: `docs/research/licences/` (saved licence texts and cards; raw copies git-ignored)

**Interfaces:**
- Produces:
  - **`THIRD_PARTY.md`:** a table with one row per component: component, version or commit, source URL, licence,
    commercial use of output (yes / no / unclear), how it is obtained, and whether it is a default.
  - **The components:** ComfyUI, ACE-Step 1.5 turbo, OpenUtau, Awata Weak v3, Oktyabrina, CHiAKi, sfizz, the piano
    SFZ, Pianist Transformer, Whisper, GigaAM, the mel-band roformer separation model, Audiobox Aesthetics, SongEval,
    and the YuE ABC tools.

- [ ] **Step 1: Fetch and save every licence or terms page** with vamp-interface's
  `scripts/research/save_source.py` into `docs/research/licences/`, failed fetches included.
- [ ] **Step 2: Fill the table.** An "unclear" goes to the backlog with the exact question.
- [ ] **Step 3: Write `README.md`.**
  - What it is, and how it works in five steps.
  - Status: "under construction, private".
  - A link to `GUIDE.md`, and an Apache-2.0 note.
- [ ] **Step 4: Write `docs/concepts.md`** (score first, guide, cover controls, noised start, what the gates mean)
  and **`docs/decisions.md`** (curated and self-contained: no links to vamp-interface).
- [ ] **Step 5: Personal-data check.** `grep -rniE "/home/|@gmail|Kirill|umka|умка"` over the repo returns nothing. Commit and
  push.

---

## Phase B: after the Russian pitch fix and the guide-voice choice

These are detailed into tasks when Phase B starts. The open research decides their interfaces. Order:

- **B1, composer port:** `scripts/music_spec` → `songfirst/compose`; `ask_kimi` → `llm.ask`; style-regression
  fixtures from `exp_output/song_spec/staged` and `exp_output/final_v3/staged`, rewritten or regenerated without Umka text (the
  snapshot is re-baselined on the new fixtures, after checking it is identical on the old ones in vamp-interface); `songfirst compose`.
- **B2, render port:** `scripts/music_symbolic` and `ou_headless` → `songfirst/render`, including the pitch model and
  the Russian fix; the `doctor` checks for .NET, OpenUtau, the voicebank, sfizz and the SFZ; `songfirst render`.
- **B3, cover port:** `run_cover.py` → `songfirst/cover` (port and input folder as settings, ComfyUI commit pinned,
  `comfyui/` nodes and the workflow JSON); `songfirst cover`, with `--start-comfy` under a memory cap.
- **B4, re-tune on the chosen default voice:** a GPU spike for guide height, K and cover strength, plus a listening
  round, for EN and RU.
- **B5, `songfirst all` and `export`:** resumable steps (temporary names, renamed when done) and the
  how-it-was-made sheet.
- **B6, example and guide:** compose a new neutral example song (original lyrics, EN and RU) end to end; the full `GUIDE.md` with timings;
  `docs/troubleshooting.md` and `docs/hardware.md`.
- **B7, vamp-interface switch:** `uv pip install -e ../songfirst`, remove `scripts/music_*`, leave pointers.

## Phase C: publication gate

- **C1:** a clean-machine run. A GPU container or fresh Linux user follows `GUIDE.md` word for word and makes the
  example song. Every deviation is fixed in the guide.
- **C2:** `THIRD_PARTY.md` complete, every default allowing commercial use of the output, .
- **C3:** a personal-data scan, CI green, the release with example audio drafted.
- **C4:** flip the repo to public. This needs Kirill's explicit go-ahead.
