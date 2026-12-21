# Global constraints (bind every task)

- Repository songfirst, local /home/newub/w/songfirst, branch phase-a. It will become PUBLIC later.
- Licence Apache-2.0.
- Use bar: makers may sell their songs. Non-commercial pieces (SongEval, CC BY-NC-SA) are opt-in extras, off by default.
- LLM: any OpenAI-compatible API via SONGFIRST_LLM_BASE_URL, SONGFIRST_LLM_API_KEY, SONGFIRST_LLM_MODEL.
- Languages en and ru. Platform Linux + NVIDIA GPU.
- No audio in git: *.wav *.flac *.mp3 *.ogg *.m4a *.aac *.opus *.aif *.aiff ignored repo-wide.
- No personal names, emails, absolute home paths (/home/<user>), listener notes or keys in any file. No real person named.
- Never mention the old example song (its name: "umka"/"умка") anywhere: files, tests, fixtures, comments, commit messages.
- No hard-coded machine paths: external locations come from song.toml, an env var, or ~/.config/songfirst/config.toml.
- Tests run on CPU with `uv run pytest` in this repo's own locked env. Never `uv run --with torch` one-offs.
- Heavy model deps (torch, whisper, audiobox_aesthetics, GigaAM) go in an optional dependency group `models`; base tests must pass without them (lazy imports, stubs).
- Subprocess calls take argument lists, never shell strings.
- Markdown: no numbered section headings.
- Commits: conventional, each ending with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do NOT push; the controller pushes.
- Leave /home/newub/w/vamp-interface untouched (read-only source for ports).
