# Second reader, before the run

## Fix first (each can give a false answer)

- **A and B: cached takes.** ComfyUI's default memory is "RAM pressure" caching: it keeps old node results. A repeated job (same seed and song) runs nothing and writes no file. `keep_lean` after `keep` changes only the file name: only the save runs, so it looks very fast with "same samples". B's 60 takes over 8 songs can repeat jobs and show flat memory. Fix: restart between cells, give B a new seed every take, and fail any take whose history lists nodes 6, 7 or 8 as cached.
- **C: voice cache.** OpenUtau keeps rendered singing in `/home/newub/w/openutau/xdg-cache` (7.8 GB). Building `ode` again may skip the singing, even in a new folder. Fix: an empty `XDG_CACHE_HOME`.
- **B: B1 may be impossible by design.** Each 101 s take keeps about 39 MB of decoded audio, so 40 takes add about 1.5 GB with no leak. Eviction starts only near 29 GB of the 32 GB limit, above B1's 24 GB peak.

## A

- Not covered: slow and different; `none` repeats itself but differs from the stored file (software changed); tiny numeric differences (no tolerance set).
- Control: another seed only proves the comparison can say "different". The 7 other songs of `mixed_lean` have no stored reference: render them under `none` first. Add an A, B, A order to catch carried-over state.
- Decisions: real.

## B

- Not covered: card out of memory without the program being killed. "Peaks above 24 GB" does not say program or card memory.
- Control: `none` is a baseline and cannot fail. A `--cache-classic` run would separate cache filling from a leak.
- Decisions: they differ. 60 takes is thin support for "runs a day".

## C

- Not covered: the piano performance network (22.7 s in `build_ode.log`) and piano render. They are not singing, loading or "our Python", and the voice-only guide discards the piano.
- Two parts above 40 % fit two answers.
- C2 cannot be measured by stamping commands: loading and singing are inside one `OuHeadless` run. Time a very short song to get load cost.
- Control: parts adding to the whole hardly can fail. "Near 110 s" can, and would catch the cache, but gives no tolerance.
- Decisions: singing runs on CPU only (`CUDA_VISIBLE_DEVICES=""`). So C1 should lead to "try the GPU" before "make ahead".
