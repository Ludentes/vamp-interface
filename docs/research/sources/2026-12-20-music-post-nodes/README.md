# Music post-production node packs — static review sources (2026-12-20)

- `pins.txt` — the exact commit reviewed for each pack (shallow clones).
- `repos/` — the clones themselves. **Git-ignored**: this repo is public and the code is third-party. Re-create with
  `git clone https://github.com/<owner>/<repo> repos/<owner>__<repo> && git -C repos/<owner>__<repo> checkout <sha>` (the SHA is in pins.txt).
- `scan-counts.txt` — our own grep counts of risky patterns per pack (torch.load, eval, subprocess, pip, routes, downloads).
- `reviews/BRIEF.md`, `reviews/SCOPE.txt` — the brief each reviewer got.
- `reviews/<pack>.md` — Kimi `kimi-for-coding/k3.1-pro` read-only static reviews (2026-12-20); `<pack>.log` holds stderr/provenance.
  The first attempt failed (ambiguous model name across two providers) and was rerun; the logs show only the rerun.

Nothing from these packs was executed. Synthesis: `docs/research/2026-12-20-music-post-production-node-review.md`.
