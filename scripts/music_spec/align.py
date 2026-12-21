"""Best-case lyric alignment for a melody drafted without syllables (YuE2).

Dynamic programming over (syllables used, notes used). Every syllable takes 1..K contiguous notes;
every vocal note is used. The objective rewards what the scorer rewards (stressed syllables on
strong positions, line ends before rests or on long notes) so YuE2 gets its best possible text
setting. If the melody has fewer notes than syllables, or more than K per syllable, no alignment
exists: that is a real G1 failure.

Usage: python -m scripts.music_spec.align DRAFT.abc LYRICS.txt [--style NAME]  -> writes DRAFT.lyrics.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .lyrics import Lyrics, load_lyrics
from .spec import Spec, from_abc
from .meter import felt
from .styles import get_style

K = 8
REPO = Path(__file__).resolve().parents[2]


def align(spec: Spec, lyr: Lyrics, style: str | None = None) -> list[str] | None:
    """style: a styles profile name (default spec.style); its push rule decides the weight a stressed syllable
    gets, from where the next syllable would start in this alignment."""
    notes, syl = spec.notes, lyr.syllables
    N, S = len(notes), len(syl)
    if N < S or N > S * K:
        return None
    w = [spec.metric_weight(n.onset) for n in notes]
    offs = tuple(d / 2 for d in get_style(style or spec.style).syncopation.push_offsets)  # eighths -> quarters

    def stress_w(j: int, k: int) -> float:
        """Weight of a stressed syllable on notes j..j+k-1: felt where the push rule puts it."""
        if not offs:
            return w[j]
        return spec.metric_weight(felt(notes[j].onset, notes[j + k].onset if j + k < N else spec.end, offs,
                                       spec.metric_weight))  # the song's end: no push past it (as Spec)
    gap_after = [(notes[i + 1].onset - n.onset - n.dur) if i + 1 < N else 4.0 for i, n in enumerate(notes)]
    beat = [spec.beat_at(n.onset) for n in notes]

    def gain(si: int, j: int, k: int) -> float:
        s = syl[si]
        g = 0.0
        if s.poly:
            g += stress_w(j, k) if s.stressed else -0.5 * w[j]
        elif s.stressed:
            g += 0.3 * stress_w(j, k)
        g -= 0.15 * (k - 1)
        last = j + k - 1
        run_dur = sum(notes[x].dur for x in range(j, j + k))
        if s.line_end:
            g += 0.5 if gap_after[last] >= 0.25 or run_dur >= beat[last] - 1e-6 else -0.5
        elif gap_after[last] >= 0.5:
            g -= 0.3
        if si > 0 and syl[si - 1].line_end and j > 0 and gap_after[j - 1] >= 0.25:
            g += 0.2  # a line starting after a rest
        return g

    NEG = float("-inf")
    best = [[NEG] * (N + 1) for _ in range(S + 1)]
    back = [[0] * (N + 1) for _ in range(S + 1)]
    best[0][0] = 0.0
    for si in range(S):
        rem = S - si - 1
        for j in range(N):
            if best[si][j] == NEG:
                continue
            for k in range(1, K + 1):
                e = j + k
                if e > N or N - e < rem:
                    break
                v = best[si][j] + gain(si, j, k)
                if v > best[si + 1][e]:
                    best[si + 1][e] = v
                    back[si + 1][e] = k
    if best[S][N] == NEG:
        return None
    runs = []
    e = N
    for si in range(S, 0, -1):
        k = back[si][e]
        runs.append(k)
        e -= k
    runs.reverse()
    lines: dict[int, list[str]] = {}
    for s, k in zip(syl, runs):
        lines.setdefault(s.line, []).extend([s.text] + ["_"] * (k - 1))
    return [" ".join(lines[i]) for i in sorted(lines)]


def draft_style(abc: Path) -> str | None:
    """The style a draft was composed in: its sidecar's `style`, else its lead sheet's `style:` header, else None."""
    side = abc.with_suffix(".lyrics.json")
    if side.is_file():
        try:
            st = json.loads(side.read_text(encoding="utf-8")).get("style")
        except (ValueError, AttributeError):
            st = None
        if st:
            return st
    lead = abc.with_suffix(".lead")
    if lead.is_file():
        m = re.search(r"^style:\s*(\S+)", lead.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="best-case lyric alignment; writes DRAFT.lyrics.json")
    ap.add_argument("abc", type=Path)
    ap.add_argument("lyrics", type=Path)
    ap.add_argument("--style", default=None, help="a styles.py profile (default: the draft's sidecar or lead sheet "
                                                 "style, else common_practice); kept in the rewritten sidecar")
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    abc, lyr_path = a.abc, a.lyrics
    chosen = a.style or draft_style(abc)  # read before the sidecar is rewritten
    style = get_style(chosen).name        # an unknown name fails here, with the known names
    spec = from_abc(abc.read_text(encoding="utf-8"), abc.stem)
    lines = align(spec, load_lyrics(lyr_path), style)
    rel = lyr_path.resolve().relative_to(REPO)
    side = {"lyrics": str(rel), "aligned_by": "scripts/music_spec/align.py (best-case DP)", "lines": lines or []}
    if chosen:  # the style travels with the draft (a plain draft's sidecar keeps its old shape)
        side["style"] = style
    if lines is None:
        side["error"] = f"no alignment: {len(spec.notes)} notes for {len(load_lyrics(lyr_path).syllables)} syllables (1..{K} notes each)"
    abc.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")
    print(abc.name, "aligned" if lines else side["error"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
