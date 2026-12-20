"""Lyric completeness: align the ASR word stream to the lyric lines, then count skipped, garbled and repeated lines.

Alignment is a weighted longest-common-subsequence (monotone, no gap costs): a reference word may pair with a
hypothesis word when their character similarity is >= SIM (exact for words of <= 2 letters). Per-line coverage is
the share of its words that found a partner. A line is
  skipped  - coverage < SKIP_COV,
  garbled  - SKIP_COV <= coverage < GARBLE_COV,
  repeated - (counted separately) a run of hypothesis words left unpaired by the alignment contains >= REPEAT_COV
             of the line's words in order (lines of >= 3 words only).
"""
from __future__ import annotations

from .textnorm import word_sim

SIM = 0.6
SKIP_COV = 0.34
GARBLE_COV = 0.67
REPEAT_COV = 0.6


def wlcs(a: list[str], b: list[str]) -> tuple[float, list[tuple[int, int]]]:
    n, m = len(a), len(b)
    S = [[word_sim(x, y) for y in b] for x in a]
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(D[i - 1][j], D[i][j - 1])
            s = S[i - 1][j - 1]
            if s >= SIM:
                best = max(best, D[i - 1][j - 1] + s)
            D[i][j] = best
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        s = S[i - 1][j - 1]
        if s >= SIM and abs(D[i][j] - (D[i - 1][j - 1] + s)) < 1e-9:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i][j] == D[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return D[n][m], pairs[::-1]


def analyse(lines: list[list[str]], hyp: list[str], hyp_times: list[float] | None = None) -> dict:
    lines = [ws for ws in lines if ws]        # a wordless line ("—") cannot be heard; never count it skipped
    ref, line_of = [], []
    for k, ws in enumerate(lines):
        ref += ws
        line_of += [k] * len(ws)
    _, pairs = wlcs(ref, hyp)
    matched_ref = {i for i, _ in pairs}
    matched_hyp = {j for _, j in pairs}
    rows = []
    for k, ws in enumerate(lines):
        idx = [i for i, l in enumerate(line_of) if l == k]
        cov = sum(i in matched_ref for i in idx) / max(len(idx), 1)
        js = [j for i, j in pairs if line_of[i] == k]
        t = None
        if hyp_times and js:
            t = [round(hyp_times[min(js)], 2), round(hyp_times[max(js)], 2)]
        rows.append({"line": k, "text": " ".join(ws), "coverage": round(cov, 3),
                     "status": "skipped" if cov < SKIP_COV else "garbled" if cov < GARBLE_COV else "ok", "time": t})
    # repeats: unpaired hypothesis runs. A run breaks only at a paired word with a paired neighbour: an isolated
    # pairing is usually a fuzzy stray ('alive'~'like') and must not split a repeated line in two.
    anchored = {j for j in matched_hyp if (j - 1) in matched_hyp or (j + 1) in matched_hyp}
    runs, cur = [], []
    for j in range(len(hyp)):
        if j in anchored:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(j)
    if cur:
        runs.append(cur)
    repeats = []
    for run in runs:
        words = [hyp[j] for j in run]
        # isolated paired words stay in the run (so a stray pairing cannot split a repeat) but are not available
        # to the repeat search: they were already used once (review finding 6: fillers between paired words)
        used = [j in matched_hyp for j in run]
        changed = True
        while changed:
            changed = False
            for k, ws in enumerate(lines):
                if len(ws) < 3:
                    continue
                avail = [w if not used[q] else "\x00" for q, w in enumerate(words)]
                score, pr = wlcs(ws, avail)
                if len(pr) >= REPEAT_COV * len(ws):
                    for _, q in pr:
                        used[q] = True
                    t = round(hyp_times[run[pr[0][1]]], 2) if hyp_times else None
                    repeats.append({"line": k, "coverage": round(len(pr) / len(ws), 3), "time": t})
                    changed = True
                    break
    extra = len(hyp) - len(matched_hyp)
    return {"lines": rows, "n_lines": len(lines),
            "skipped_lines": sum(r["status"] == "skipped" for r in rows),
            "garbled_lines": sum(r["status"] == "garbled" for r in rows),
            "repeated_lines": len(repeats), "repeats": repeats,
            "line_coverage_mean": round(sum(r["coverage"] for r in rows) / max(len(rows), 1), 3),
            "unaligned_hyp_words": extra}
