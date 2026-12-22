# Why blues and jazz covers lose their words (root-cause notes, 2026-12-22)

Kirill: "0.3 is way too low. We might need to rethink the approach. Starting with root cause."

## Evidence so far (CPU only; the GPU run was stopped from adding variant arms)

Harness v1.4 (`run_guides.sh`, CPU) on the exact guide audio each cover was made from, next to the best K=3 cover:

| song | guide recall | guide skipped | guide line cov | best cover recall | cover skipped | ACE aas coverage (K=3 median) |
|---|---|---|---|---|---|---|
| modal | 1.00 | 0 | 1.00 | 0.92 | 0 | 0.93 |
| jazz | 0.68 | 0 | 0.80 | 0.27 | 3 | 0.59 |
| blues | 0.50 | 2 | 0.67 | 0.34 | 4 | 0.77 |

Past runs' ACE aas coverage medians: 0.80–0.98 (`exp_output/*/aas`).

- Two layers lose words. The blues and jazz guides are already less intelligible than the modal guide, and ACE then
  loses much more on them (jazz 0.68 → 0.27) than on the modal song (1.00 → 0.92).
- Guide note timing (`syllable_rate.py` on the sung score MIDI):

  | guide | notes/s | median note | notes < 0.25 s | pitch |
  |---|---|---|---|---|
  | v3b RU (working reference) | 1.12 | 0.91 s | 0.00 | 55–69 |
  | modal | 1.41 | 0.62 s | 0.00 | 64–71 |
  | blues | 0.72 | 1.00 s | 0.00 | 64–76 |
  | jazz | 1.27 | 0.70 s | 0.44 | 63–77 |

- What differs between the working songs (v3b, modal, electro-swing RU recall 0.87) and the failing ones:
  - the band texture in the guide: walking bass, rootless comping in the vocal register, brushes or ride
    (electro had bass, stabs, kick and clap; modal a riff);
  - the feel: shuffle at 2.0 (blues), swing at 1.39 with 44 % of notes under 0.25 s (jazz); electro swung at 1.5 and
    kept its words, so swing alone does not explain it;
  - a higher top note (76–77 against 69–71);
  - blues only: repeated AAB lines. The ASR collapses repeats (both line-1 copies skipped in the cover), so part of
    the blues number is the measurement;
  - jazz only: non-standard section tags `[a]`/`[b]` (the GPU worker tried verse tags as an arm), and a wrong stress
    mark in the approved file, «Пропала́» (should be «Пропа́ла»; fixed 2026-12-22).

## Not yet shown

No single factor is isolated. Next: a one-factor-at-a-time spike on the jazz song (same seeds, K=3), each arm scored on
its guide (CPU) and its covers: (1) vocal-only guide (`--acc none`), (2) straight-feel guide, (3) top note lowered,
(4) standard section tags. Blues: re-score with repeated lines merged to separate the measurement from the singing.

## Result of the jazz spike (2026-12-22, `../spike_jazz_words/report.md`)

Answer (a): the band texture in the guide. K=3 median recall: baseline 0.09, vocal-only guide 0.82, straight guide with
band 0.21, vocal-only straight 0.81, neutral caption 0.32. Every guide itself reads 0.68–0.82, so the words are lost
inside ACE. Cost: the vocal-only covers stop swinging (1.45 → about 1.08 by the probe, which is unreliable near 1.0).
Next: which band element (thinner band: bass + ride, no comping in the vocal register) and swing measured on the
separated vocal; blues re-run vocal-only to confirm it generalises.
