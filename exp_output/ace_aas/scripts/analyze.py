"""Compare AAS (node JSON) against the Whisper reference, per line and per song.

Whisper side: lyric words (normalised) are globally aligned to the transcript words with a monotonic DP that
maximises the summed fuzzy word similarity (difflib ratio >= SIM_MIN counts as a match; gaps are free, so
repeats and hallucinated words cost nothing). Per lyric line: word recall = matched words / line words, and WER
of the line against the transcript span between its first and last matched word (1.0 if nothing matched).
A line is "missed" by Whisper when recall < MISS_RECALL (0.5; 0.34 and 0.67 reported as sensitivity).

AAS side (from the node JSON): per-line coverage, mean_peak, path_conf, path_frames, consensus_peak; song-level
dit_score, lm_score, line_coverage_mean. Pre-registered rule: AAS says "missed" when line coverage < 0.5.

Usage: python analyze.py [--model large-v3]  (writes exp_output/ace_aas/results/*.json|csv|md)
"""
import argparse
import csv
import difflib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau

OUT = Path(__file__).resolve().parents[1]
SIM_MIN = 0.6
MISS_RECALL = 0.5


def norm_words(text):
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    t = re.sub(r"[^\w\s']", " ", t).replace("'", "")
    return [w for w in t.split() if w]


def lyric_lines(lyrics_text):
    return [l.strip() for l in lyrics_text.splitlines() if l.strip() and not l.strip().startswith("[")]


def align(lw, tw):
    """Monotonic alignment maximising fuzzy similarity. Returns match list: lyric idx -> transcript idx or -1."""
    n, m = len(lw), len(tw)
    sim = np.zeros((n, m))
    for i, a in enumerate(lw):
        for j, b in enumerate(tw):
            r = difflib.SequenceMatcher(None, a, b).ratio()
            sim[i, j] = r if r >= SIM_MIN else 0.0
    D = np.zeros((n + 1, m + 1))
    B = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (D[i - 1, j - 1] + sim[i - 1, j - 1] if sim[i - 1, j - 1] > 0 else -1, D[i - 1, j], D[i, j - 1])
            k = int(np.argmax(opts))
            D[i, j], B[i, j] = opts[k], k
    match = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        k = B[i, j]
        if k == 0:
            match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return match


def wer(ref, hyp):
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d.copy(), i
        for j, h in enumerate(hyp, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def whisper_lines(lines, transcript_words):
    lw, owner = [], []
    for li, l in enumerate(lines):
        ws = norm_words(l)
        lw += ws
        owner += [li] * len(ws)
    tw = transcript_words
    match = align(lw, tw)
    out = []
    for li, l in enumerate(lines):
        idx = [k for k, o in enumerate(owner) if o == li]
        hits = [match[k] for k in idx if match[k] >= 0]
        recall = len(hits) / len(idx)
        span = tw[min(hits):max(hits) + 1] if hits else []
        out.append({"line": l, "recall": recall, "wer": wer(norm_words(l), span) if hits else 1.0,
                    "t_first_word": min(hits) if hits else None})
    return out


def auroc(scores, labels):
    """P(score of a sung line > score of a missed line); labels 1 = missed. Ties count 0.5."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 0], s[y == 1]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    a = ap.parse_args()
    res_dir = OUT / "results"
    res_dir.mkdir(exist_ok=True)
    rows, songs = [], []
    for jf in sorted((OUT / "aas").glob("*.json")):
        tag = jf.stem
        wf = OUT / "whisper" / f"{tag}.{a.model}.json"
        if not wf.exists():
            continue
        lset, lang, seed = tag.split("_")
        aas = json.loads(jf.read_text(encoding="utf-8"))
        wh = json.loads(wf.read_text(encoding="utf-8"))
        lyr = (OUT / "scripts/workflows" / f"lyrics_{lset}_{lang}.txt").read_text(encoding="utf-8")
        lines = lyric_lines(lyr)
        twords, tstart = [], []
        for sg in wh["segments"]:
            for ww in sg["words"]:
                for w in norm_words(ww["w"]):
                    twords.append(w)
                    tstart.append(sg["start"])
        wl = whisper_lines(lines, twords)
        al = [l for l in aas["lines"] if not l["is_tag"]]
        assert len(al) == len(lines), (tag, len(al), len(lines))
        for k, (w, x) in enumerate(zip(wl, al)):
            rows.append({"tag": tag, "set": lset, "lang": lang, "seed": int(seed[1:]), "line_no": k,
                         "line": w["line"], "w_recall": w["recall"], "w_wer": w["wer"],
                         "missed": int(w["recall"] < MISS_RECALL),
                         "w_seg_start": tstart[w["t_first_word"]] if w["t_first_word"] is not None else None,
                         **{f"aas_{key}": x[key] for key in ("coverage", "mean_peak", "path_conf", "path_frames",
                                                              "consensus_peak", "start_s", "end_s")}})
        songs.append({"tag": tag, "set": lset, "lang": lang, "seed": int(seed[1:]),
                      "dit_score": aas["dit_score"], "lm_score": aas["lm_score"],
                      "dit_cov": aas["dit_components"]["coverage"], "dit_mono": aas["dit_components"]["monotonicity"],
                      "dit_conf": aas["dit_components"]["path_confidence"],
                      "line_cov_mean": aas["line_coverage_mean"],
                      "w_recall_mean": float(np.mean([w["recall"] for w in wl])),
                      "w_wer_mean": float(np.mean([w["wer"] for w in wl])),
                      "w_lines_sung": int(sum(w["recall"] >= MISS_RECALL for w in wl)),
                      "n_lines": len(wl),
                      "aas_forward_s": aas["meta"]["forward_s"], "aas_total_s": aas["meta"]["total_s"],
                      "aas_peak_vram_gb": aas["meta"]["peak_vram_alloc_gb"],
                      "aas_extra_vram_gb": aas["meta"]["forward_extra_vram_gb"],
                      "whisper_s": wh["seconds"]})

    for name, data in (("lines", rows), ("songs", songs)):
        with open(res_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    summary = {"n_songs": len(songs), "n_lines": len(rows), "sim_min": SIM_MIN, "miss_recall": MISS_RECALL}
    # ---- per line
    def line_block(sub, label):
        y = [r["missed"] for r in sub]
        blk = {"n": len(sub), "n_missed_whisper": int(sum(y))}
        for thr_name, thr in (("miss_recall_0.34", 0.34), ("miss_recall_0.5", 0.5), ("miss_recall_0.67", 0.67)):
            yy = [int(r["w_recall"] < thr) for r in sub]
            blk[f"{thr_name}_n_missed"] = int(sum(yy))
            blk[f"{thr_name}_auroc"] = {k: auroc([r[f"aas_{k}"] for r in sub], yy)
                                        for k in ("coverage", "mean_peak", "path_conf", "path_frames", "consensus_peak")}
        pred = [int(r["aas_coverage"] < 0.5) for r in sub]
        tp = sum(p and t for p, t in zip(pred, y))
        blk["rule_cov_lt_0.5"] = {"flagged": int(sum(pred)), "tp": tp,
                                  "precision": tp / sum(pred) if sum(pred) else None,
                                  "recall": tp / sum(y) if sum(y) else None}
        # best threshold on mean_peak (descriptive, in-sample)
        best = None
        for thr in np.unique([r["aas_mean_peak"] for r in sub]):
            p = [int(r["aas_mean_peak"] <= thr) for r in sub]
            tp = sum(a and b for a, b in zip(p, y))
            prec = tp / sum(p) if sum(p) else 0
            rec = tp / sum(y) if sum(y) else 0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            if best is None or f1 > best["f1"]:
                best = {"thr": float(thr), "precision": prec, "recall": rec, "f1": f1}
        blk["mean_peak_best_f1_in_sample"] = best
        blk["spearman_wrecall_vs_mean_peak"] = spearmanr([r["w_recall"] for r in sub],
                                                         [r["aas_mean_peak"] for r in sub]).statistic
        blk["spearman_wrecall_vs_path_conf"] = spearmanr([r["w_recall"] for r in sub],
                                                         [r["aas_path_conf"] for r in sub]).statistic
        return blk

    summary["lines_all"] = line_block(rows, "all")
    for lset in sorted({r["set"] for r in rows}):
        for lang in sorted({r["lang"] for r in rows}):
            sub = [r for r in rows if r["set"] == lset and r["lang"] == lang]
            if sub:
                summary[f"lines_{lset}_{lang}"] = line_block(sub, f"{lset}_{lang}")

    # ---- per song: rank correlation and best-of-N within each (set, lang) group
    groups = {}
    for s in songs:
        groups.setdefault((s["set"], s["lang"]), []).append(s)
    summary["songs"] = {}
    for (lset, lang), g in sorted(groups.items()):
        wq = [s["w_recall_mean"] for s in g]
        blk = {"n": len(g), "w_recall_mean_by_seed": {s["seed"]: round(s["w_recall_mean"], 3) for s in g},
               "dit_score_by_seed": {s["seed"]: s["dit_score"] for s in g}}
        for key in ("dit_score", "lm_score", "dit_cov", "dit_conf", "line_cov_mean"):
            v = [s[key] for s in g]
            blk[f"spearman_{key}_vs_w_recall"] = spearmanr(v, wq).statistic
            blk[f"kendall_{key}_vs_w_recall"] = kendalltau(v, wq).statistic
            blk[f"spearman_{key}_vs_neg_wer"] = spearmanr(v, [-s["w_wer_mean"] for s in g]).statistic
        for nname, sub in (("best_of_8_seeds_101_108", [s for s in g if s["seed"] <= 108]), ("best_of_all", g)):
            if not sub:
                continue
            sq = [s["w_recall_mean"] for s in sub]
            order = sorted(sub, key=lambda s: (-s["w_recall_mean"], s["w_wer_mean"]))
            bo = {"n": len(sub), "group_w_recall_mean": float(np.mean(sq)), "group_w_recall_max": float(max(sq)),
                  "group_w_recall_min": float(min(sq)), "random_pick_expected_rank": (len(sub) + 1) / 2}
            for key in ("dit_score", "lm_score", "line_cov_mean"):
                top = max(sub, key=lambda s: s[key])
                bo[f"by_{key}"] = {"seed": top["seed"], "w_recall": top["w_recall_mean"],
                                   "w_wer": top["w_wer_mean"], "w_lines_sung": top["w_lines_sung"],
                                   "whisper_rank_1_best": 1 + [s["seed"] for s in order].index(top["seed"])}
            blk[nname] = bo
        summary["songs"][f"{lset}_{lang}"] = blk
    allg = songs
    summary["songs_pooled_spearman_dit_vs_w_recall"] = spearmanr([s["dit_score"] for s in allg],
                                                                 [s["w_recall_mean"] for s in allg]).statistic
    ts = [(r["aas_start_s"], r["w_seg_start"]) for r in rows if r["w_seg_start"] is not None and not r["missed"]]
    d = np.abs(np.array([a - b for a, b in ts]))
    summary["timing_agreement_sung_lines"] = {"n": len(ts), "median_abs_s": float(np.median(d)),
                                              "frac_within_1s": float((d <= 1).mean()),
                                              "frac_within_3s": float((d <= 3).mean()),
                                              "note": "AAS line start vs start of the Whisper segment holding the "
                                                      "line's first matched word (segment-level, so coarse)"}
    summary["runtime"] = {
        "aas_forward_s_median": float(np.median([s["aas_forward_s"] for s in songs])),
        "aas_total_s_median": float(np.median([s["aas_total_s"] for s in songs])),
        "aas_total_s_max": float(np.max([s["aas_total_s"] for s in songs])),
        "aas_peak_vram_gb_max": float(np.max([s["aas_peak_vram_gb"] for s in songs])),
        "aas_extra_vram_gb_max": float(np.max([s["aas_extra_vram_gb"] for s in songs])),
        "whisper_s_median": float(np.median([s["whisper_s"] for s in songs])),
    }
    (res_dir / f"summary.{a.model}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1,
                                                                 default=float), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
