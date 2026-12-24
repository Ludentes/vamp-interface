"""The line rule: ACE loses the words of a sung line that takes long and has few notes.

Limits from one blues (docs/research/2026-12-22-ace-cover-input-math.md, exp_output/fundamentals_acceptance/spike_blues_phrase):
at most 11 s from the first to the end of the last note, at least 1 note per second. A warning, not a stop."""
from __future__ import annotations

MAX_LINE_S = 11.0
MIN_NOTES_PER_S = 1.0


def report(vocal, bpm: float) -> dict:
    """vocal: notes with onset and dur in quarters, line (0-based), kind; breaths are left out."""
    by_line: dict[int, list] = {}
    for n in vocal:
        if n.kind != "breath":
            by_line.setdefault(n.line, []).append(n)
    lines, warnings = [], []
    for k in sorted(by_line):
        ns = by_line[k]
        s = (max(n.onset + n.dur for n in ns) - min(n.onset for n in ns)) * 60.0 / bpm
        rate = len(ns) / s if s > 0 else float("inf")
        lines.append({"line": k + 1, "seconds": round(s, 2), "notes": len(ns), "notes_per_s": round(rate, 2)})
        why = []
        if s > MAX_LINE_S + 1e-6:
            why.append(f"{s:.1f} s long (at most {MAX_LINE_S:g} s)")
        if rate < MIN_NOTES_PER_S - 1e-6:
            why.append(f"{rate:.2f} notes per second (at least {MIN_NOTES_PER_S:g})")
        if why:
            warnings.append(f"line {k + 1}: {'; '.join(why)}. ACE tends to lose the words of such lines: make it shorter or denser")
    return {"lines": lines, "warnings": warnings}
