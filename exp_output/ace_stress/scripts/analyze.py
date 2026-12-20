"""Tables for report.md from results/probe/*.json (no GPU, plain python3 + numpy).

Text path: per variant, stress-correct rate (combo prominence == lexical stress) over confidently aligned words,
split into words inside a line vs the line's last word (ACE stretches the line-final syllable whatever it is),
with a take-level bootstrap 90 % interval, and the trap-word rate.
Melody path: per guide, rate of "prominent syllable == the guide's long-note syllable" and "== lexical stress".
Usage: python3 analyze.py > results/tables.md
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(HERE))
from probe import parse_lyrics  # noqa: E402
from probe_all import TRAPS  # noqa: E402


def line_final_words(lyrics_path):
    _, lines = parse_lyrics(lyrics_path)
    fin = set()
    for li, ws in enumerate(lines):
        poly = [w for w in ws if w["stress"] is not None and len(w["sylls"]) > 1]
        if poly and ws[-1] is poly[-1]:
            fin.add((li, poly[-1]["text"]))
    return fin


def boot(takes, key, n=2000, seed=0):
    """takes: list of (ok, n) per take -> 90 % interval of the pooled rate, resampling takes."""
    rnd = random.Random(seed)
    if not takes:
        return None, None
    vals = []
    for _ in range(n):
        s = [rnd.choice(takes) for _ in takes]
        tot = sum(x[1] for x in s)
        vals.append(sum(x[0] for x in s) / tot if tot else np.nan)
    return float(np.nanpercentile(vals, 5)), float(np.nanpercentile(vals, 95))


def load_log(name):
    p = ARCH / "logs" / name
    recs = {}
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("status") == "success":
                recs[r["tag"]] = r
    return list(recs.values())


FILTER = "verified"     # "verified": MMS onset confirmed by ASR within 0.35 s; "conf": MMS char prob >= 0.2
VER = json.loads((ARCH / "results/verified.json").read_text()) if (ARCH / "results/verified.json").exists() else {}


def keep(tag, w):
    if FILTER == "conf":
        return not w["low_conf"]
    return VER.get(tag, {}).get(f"{w['line']}|{w['word']}", {}).get("verified", False)


def text_table():
    out = ["### Text path (text2music, LM on; 5 seeds per variant, 15 for plain, acute, caps, lengthen, latin_acute, latin_plain: 18 measurable words per take)", "",
           "Rates are over the measured polysyllabic words (see the filter line). *inner* = not the line's last word; *final* = the "
           "line's last word, where ACE stretches the last syllable regardless of stress. 90 % interval: take-level "
           "bootstrap. Chance for 2-syllable words is 0.5.", "",
           "| lang | variant | measured / all | correct, all | correct, inner [90 % CI] | correct, final | traps (inner) | AAS line cov |",
           "|---|---|---|---|---|---|---|---|"]
    recs = load_log("gen_text.jsonl")
    groups = defaultdict(list)
    for r in recs:
        groups[(r["lang"], r["variant"])].append(r)
    order = {"plain": 0, "plain_e": 1, "acute": 2, "caps": 3, "plus": 4, "lengthen": 5, "hyphen": 6, "respell": 7,
             "latin_acute": 8}
    rows = []
    for (lang, var), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "ru", order.get(kv[0][1], 99))):
        fin = line_final_words(ARCH / f"lyrics/stress_test.{lang}.txt")
        a = defaultdict(int)
        takes_inner = []
        cov = []
        for r in rs:
            res = json.loads((ARCH / "results/probe" / f"{r['tag']}.json").read_text())
            aas = ARCH / "aas" / f"{r['tag']}.json"
            if aas.exists():
                cov.append(json.loads(aas.read_text()).get("line_coverage_mean") or 0)
            ti = [0, 0]
            a["all"] += res["n_words"]
            for w in res["words"]:
                if not keep(r["tag"], w):
                    continue
                ok = w["pred_combo"] == w["stress"]
                a["conf"] += 1
                a["ok"] += ok
                if (w["line"], w["word"]) in fin:
                    a["fn"] += 1
                    a["fok"] += ok
                else:
                    a["in"] += 1
                    a["iok"] += ok
                    ti[0] += ok
                    ti[1] += 1
                    if w["word"] in TRAPS[lang]:
                        a["tn"] += 1
                        a["tok"] += ok
            takes_inner.append(tuple(ti))
        lo, hi = boot(takes_inner, None)
        f = lambda k, n: f"{a[k] / a[n]:.2f}" if a[n] else "-"
        row = {"lang": lang, "variant": var, "takes": len(rs), "conf": a["conf"], "all": a["all"],
               "rate_all": a["ok"] / a["conf"] if a["conf"] else None,
               "rate_inner": a["iok"] / a["in"] if a["in"] else None, "ci": [lo, hi],
               "rate_final": a["fok"] / a["fn"] if a["fn"] else None,
               "trap_inner": a["tok"] / a["tn"] if a["tn"] else None, "trap_n": a["tn"],
               "aas_cov": float(np.mean(cov)) if cov else None}
        rows.append(row)
        out.append(f"| {lang} | {var} | {a['conf']}/{a['all']} | {f('ok', 'conf')} | {f('iok', 'in')} "
                   f"[{lo:.2f}, {hi:.2f}] (n={a['in']}) | {f('fok', 'fn')} (n={a['fn']}) | {f('tok', 'tn')} (n={a['tn']}) | "
                   f"{np.mean(cov):.2f} |")
    return out, rows


def cover_table():
    recs = load_log("gen_cover.jsonl")
    out = ["### Melody path (cover mode, our node, strength 1.0 unless cs0.5, timbre none; text as in the text column; 6 or 12 seeds per cell, 18 measurable words per take)", "",
           "*follows guide* = the prominent syllable is the one the guide put on the long, high note (the lexical "
           "stress in the right guide, the moved one in the wrong guide). *lexically correct* = prominent syllable is "
           "the real stress. Words of the guide whose long note is the lexical stress in both guides (none here) are "
           "not double counted.", "",
           "| lang | guide | text | measured / all | follows guide [90 % CI] | lexically correct | inner words: follows guide |",
           "|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in recs:
        groups[(r["lang"], r["guide"], r["text"], r.get("strength", 1.0))].append(r)
    rows = []
    for (lang, g, text, cs), rs in sorted(groups.items()):
        meta = json.loads((ARCH / "guides" / f"{lang}_{g}_score.json").read_text())
        _, glines = parse_lyrics(meta["lyrics"])        # the guide's own accent marks
        gacc = {(li, w["text"]): w["stress"] for li, ws in enumerate(glines) for w in ws}
        fin = line_final_words(meta["probe_lyrics_right"])
        a = defaultdict(int)
        takes = []
        for r in rs:
            res = json.loads((ARCH / "results/probe" / f"{r['tag']}.json").read_text())
            t = [0, 0]
            a["all"] += res["n_words"]
            for w in res["words"]:
                if not keep(r["tag"], w):
                    continue
                fol = w["pred_combo"] == gacc.get((w["line"], w["word"]))
                a["conf"] += 1
                a["fol"] += fol
                a["lex"] += w["pred_combo"] == w["stress"]
                if (w["line"], w["word"]) not in fin:
                    a["in"] += 1
                    a["ifol"] += fol
                t[0] += fol
                t[1] += 1
            takes.append(tuple(t))
        lo, hi = boot(takes, None)
        rows.append({"lang": lang, "guide": g, "text": text, "strength": cs, "conf": a["conf"], "all": a["all"],
                     "follows": a["fol"] / a["conf"] if a["conf"] else None, "ci": [lo, hi],
                     "lexical": a["lex"] / a["conf"] if a["conf"] else None,
                     "inner_follows": a["ifol"] / a["in"] if a["in"] else None})
        cs_s = "" if cs == 1.0 else f" cs{cs:g}"
        if not a["conf"]:
            out.append(f"| {lang} | {g}{cs_s} | {text} | 0/{a['all']} | - | - | - |")
            continue
        out.append(f"| {lang} | {g}{cs_s} | {text} | {a['conf']}/{a['all']} | {a['fol'] / a['conf']:.2f} [{lo:.2f}, {hi:.2f}] | "
                   f"{a['lex'] / a['conf']:.2f} | {(a['ifol'] / a['in']) if a['in'] else float('nan'):.2f} (n={a['in']}) |")
    return out, rows


def main():
    global FILTER
    if len(sys.argv) > 1:
        FILTER = sys.argv[1]
    print(f"Word filter: **{FILTER}**\n")
    t, trows = text_table()
    c, crows = cover_table() if (ARCH / "logs/gen_cover.jsonl").exists() else ([], [])
    print("\n".join(t + [""] + c))
    (ARCH / f"results/tables_{FILTER}.json").write_text(json.dumps({"text": trows, "cover": crows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
