"""Probe: are word endings swallowed? Listen-free check on the harness's GigaAM transcript (no new ASR run).

Text side (per harness JSON): the reference words (lyric file, harness normalise) are aligned to the GigaAM
hypothesis with difflib on words. Each reference word is then
  exact     the same word in the hypothesis,
  ending    aligned to a different hypothesis word that shares its first max(3, len-2) letters' stem (prefix of
            length >= 3 equal, the rest differs) or is a strict prefix/extension: the start is heard, the end is not,
  other     aligned to something else, or missing.
Reported separately for line-final words and the other words, and for words whose last syllable is unstressed.

Score side (per guide build score.json): for each word, the duration (quarters) of its last note, and for each line
the rest between its last note's end and the next line's first onset.

Usage: python3 endings.py text HARNESS_JSON... ; python3 endings.py score BUILD_DIR...
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_eval.textnorm import lyric_lines, normalise  # noqa: E402

VOW = set("аеиоуыэюяё")


def classify(r: str, h: str | None) -> str:
    if h is None:
        return "other"
    if h == r:
        return "exact"
    n = 0
    while n < min(len(r), len(h)) and r[n] == h[n]:
        n += 1
    if n >= 3 and n >= len(r) - 3:
        return "ending"
    return "other"


def text(paths):
    tot = {}
    rows = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        lines = lyric_lines(d["lyrics"])
        ref, final = [], []
        for ln in lines:
            w = normalise(ln, "ru")
            ref += w
            final += [i == len(w) - 1 for i in range(len(w))]
        hyp = normalise(d["dims"]["intelligibility"]["asr"]["gigaam"]["hyp"], "ru")
        sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
        align = [None] * len(ref)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    align[i1 + k] = hyp[j1 + k]
            elif tag == "replace":
                for k in range(i2 - i1):
                    align[i1 + k] = hyp[j1 + k] if j1 + k < j2 else None
        c = {"final": {"exact": 0, "ending": 0, "other": 0}, "inner": {"exact": 0, "ending": 0, "other": 0}}
        examples = []
        for r, h, f in zip(ref, align, final):
            k = classify(r, h)
            c["final" if f else "inner"][k] += 1
            if k == "ending":
                examples.append(f"{r}->{h}")
        row = {"label": d.get("label", Path(p).stem), "n_final": sum(c["final"].values()),
               "n_inner": sum(c["inner"].values())}
        for g in ("final", "inner"):
            n = max(1, sum(c[g].values()))
            row[f"{g}_exact"] = round(c[g]["exact"] / n, 3)
            row[f"{g}_ending_lost"] = round(c[g]["ending"] / n, 3)
            row[f"{g}_missing"] = round(c[g]["other"] / n, 3)
        row["examples"] = examples[:12]
        rows.append(row)
    print("| take | final exact | final ending lost | final missing | inner exact | inner ending lost | inner missing |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['label']} | {r['final_exact']} | {r['final_ending_lost']} | {r['final_missing']} | "
              f"{r['inner_exact']} | {r['inner_ending_lost']} | {r['inner_missing']} |")
    for r in rows:
        print(r["label"], "ending-lost examples:", ", ".join(r["examples"]))
    return rows


def score(builds):
    for b in builds:
        s = json.loads((Path(b) / "logs/score.json").read_text())
        beat = 60.0 / s["bpm"]
        voc = [v for v in s["vocal"] if v["kind"] != "breath"]
        words = {}
        for i, v in enumerate(voc):
            if v["word"] >= 0:
                words.setdefault(v["word"], []).append(v)
        last_dur = [ws[-1]["dur_q"] for ws in words.values()]
        line_last = {}
        line_first = {}
        for v in voc:
            if v["line"] < 0:
                continue
            line_last[v["line"]] = max(line_last.get(v["line"], 0), v["onset_q"] + v["dur_q"])
            line_first[v["line"]] = min(line_first.get(v["line"], 1e9), v["onset_q"])
        final_note = {}
        for v in voc:
            if v["line"] >= 0 and abs(v["onset_q"] + v["dur_q"] - line_last[v["line"]]) < 1e-6:
                final_note[v["line"]] = v["dur_q"]
        rests = [line_first[l + 1] - line_last[l] for l in sorted(line_last) if l + 1 in line_first]
        lf = [final_note[l] for l in sorted(final_note)]
        short = sum(1 for x in last_dur if x <= 0.5)
        print(f"{Path(b).name}: words {len(last_dur)}, last-note of word <= 0.5 q (eighth): {short} "
              f"({short / len(last_dur):.0%}); line-final note q: min {min(lf)}, median {sorted(lf)[len(lf) // 2]}, "
              f"<= 1 q: {sum(1 for x in lf if x <= 1.0)}/{len(lf)}; rest before next line q: min {min(rests)}, "
              f"median {sorted(rests)[len(rests) // 2]}, == 0: {sum(1 for x in rests if x <= 1e-6)}/{len(rests)}, "
              f"<= 0.5: {sum(1 for x in rests if x <= 0.5)}/{len(rests)}")
        print("   line-final note q:", lf)
        print("   rest before next line q:", [round(x, 2) for x in rests])


if __name__ == "__main__":
    {"text": text, "score": score}[sys.argv[1]](sys.argv[2:])
