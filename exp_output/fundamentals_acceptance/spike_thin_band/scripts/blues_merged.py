"""Scratch (spike_thin_band) Part 3: re-score blues guides/covers with the repeated AAB lines merged (a repeated line
counted once). Uses each harness JSON's stored ASR hypothesis words (no re-transcription). Reference = the lyric lines
with an identical consecutive line dropped (stanza: line1, line1, line3 -> line1, line3); recall = the harness's exact
multiset recall of those reference words in the full hypothesis (so one clear sung repeat is enough); skipped lines =
completeness.analyse on the merged line list. 'orig' columns re-derive the harness numbers as a check.
Usage (repo root): .venv-music/bin/python -I blues_merged.py   (writes results/blues_merged.json)"""
import json, statistics as st, sys
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval.textnorm import lyric_lines, normalise, recall
from scripts.music_eval import completeness as comp
R = "/home/newub/w/vamp-interface/"; F = R + "exp_output/fundamentals_acceptance/"; T = F + "spike_thin_band/"
lines = lyric_lines(F + "lyrics/umka_blues.ru.txt")
merged = [l for i, l in enumerate(lines) if i == 0 or l != lines[i - 1]]
print(len(lines), "lines ->", len(merged), "merged")
def score(path, backend):
    d = json.load(open(path))["dims"]["intelligibility"]["asr"][backend]
    hyp = d["hyp"].split()
    out = {}
    for name, ls in (("orig", lines), ("merged", merged)):
        lw = [normalise(l, "ru") for l in ls]; ref = [w for x in lw for w in x]
        c = comp.analyse(lw, hyp)
        out[name] = {"recall": round(recall(ref, hyp), 3), "skipped": c["skipped_lines"], "n_lines": c["n_lines"]}
    out["harness_recall"] = d["word_recall"]
    return out
sets = {"baseline_k3": [F + f"blues/cover/results/harness/cov_blues_k3_s{s}.json" for s in range(1, 9)],
        "vocal_only_k3": [T + f"results/harness/bl_a1_k3_s{s}.json" for s in range(1, 9)]}
guides = {"guide_texture(baseline)": F + "diagnosis_recall/guide_blues.json", "guide_vocal_only": T + "results/guide_blues_none.json"}
res = {}
for backend in ("gigaam", "whisper"):
    for k, fs in sets.items():
        rows = [score(f, backend) for f in fs]
        res[f"{k}/{backend}"] = {"rows": rows, **{f"{n}_{m}_median": st.median(r[n][m] for r in rows) for n in ("orig", "merged") for m in ("recall", "skipped")},
                                 "orig_recall_range": [min(r["orig"]["recall"] for r in rows), max(r["orig"]["recall"] for r in rows)],
                                 "merged_recall_range": [min(r["merged"]["recall"] for r in rows), max(r["merged"]["recall"] for r in rows)]}
    for k, f in guides.items():
        res[f"{k}/{backend}"] = score(f, backend)
json.dump(res, open(T + "results/blues_merged.json", "w"), indent=1, ensure_ascii=False)
for k, v in res.items():
    print(k, {a: b for a, b in v.items() if a != "rows"})
