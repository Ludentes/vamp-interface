"""Cross-check the MMS forced alignment against independent word-timed ASR (GigaAM RU / Whisper EN), and mark
"verified" words: the ASR heard a word that matches (difflib ratio >= 0.6 on normalised text, ё=е) within
+-TOL s of the MMS word onset. Verified words were sung recognisably where the probe measured them.
Writes results/verified.json {tag: {line|word: {"asr": text, "dt": s}}} and prints agreement per log.
Usage: python3 crosscheck.py"""
import difflib, json, re
from pathlib import Path
import numpy as np
ARCH = Path(__file__).resolve().parents[1]
TOL = 0.35

def norm(s):
    return re.sub(r"[^a-zа-я]", "", s.lower().replace("ё", "е"))

asr = {}
for l in (ARCH / "logs/asr_words.jsonl").read_text().splitlines():
    r = json.loads(l)
    asr[str(Path(r["audio"]).resolve())] = r["words"]
ver = {}
for lg in ("gen_text.jsonl", "gen_cover.jsonl"):
    tot = ok = 0
    offs = []
    for l in (ARCH / "logs" / lg).read_text().splitlines():
        r = json.loads(l)
        if r.get("status") != "success":
            continue
        words = asr.get(str((ARCH / "audio" / r["audio"]).resolve()))
        if words is None or not (ARCH / "results/probe" / f"{r['tag']}.json").exists():
            continue
        res = json.loads((ARCH / "results/probe" / f"{r['tag']}.json").read_text())
        v = {}
        for w in res["words"]:
            t = w["sylls"][0]["t0"]
            best = None
            for ts, txt in words or []:
                n = norm(txt)
                if not n or abs(ts - t) > 1.5:
                    continue
                # ASR may glue words ("дверивищит"): accept a match on any substring window too
                rat = max(difflib.SequenceMatcher(None, n, norm(w["word"])).ratio(),
                          max((difflib.SequenceMatcher(None, n[i:i + len(w["word"])], norm(w["word"])).ratio()
                               for i in range(0, max(1, len(n) - len(w["word"]) + 1))), default=0) - 0.05)
                if rat >= 0.6 and (best is None or abs(ts - t) < abs(best[0] - t)):
                    best = (ts, txt)
            tot += 1
            if best is not None:
                offs.append(best[0] - t)
            good = best is not None and abs(best[0] - t) <= TOL
            ok += good
            v[f"{w['line']}|{w['word']}"] = {"asr": best[1] if best else None,
                                             "dt": round(best[0] - t, 3) if best else None, "verified": good}
        ver[r["tag"]] = v
    print(lg, f"words {tot}, verified {ok} ({ok / max(tot, 1):.2f}); ASR-minus-MMS onset median "
              f"{np.median(offs) if offs else float('nan'):.2f} s, |.|<0.35 s in {np.mean(np.abs(offs) < 0.35) if offs else 0:.2f} of matches")
(ARCH / "results/verified.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1))


# ---- lyric recall per take: share of the lyric's words (>= 3 letters) that the ASR heard anywhere (fuzzy >= 0.75)
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
sys.path.insert(0, str(ARCH / "scripts"))
from probe import parse_lyrics  # noqa: E402

rec_rows = {}
agg = defaultdict(list)
for lg in ("gen_text.jsonl", "gen_cover.jsonl"):
    for l in (ARCH / "logs" / lg).read_text().splitlines():
        r = json.loads(l)
        if r.get("status") != "success":
            continue
        words = asr.get(str((ARCH / "audio" / r["audio"]).resolve()))
        if words is None:
            continue
        heard = [norm(t) for _, t in words]
        lyr = r.get("probe_lyrics") or str(ARCH / f"lyrics/stress_test.{r['lang']}.txt")
        _, lines = parse_lyrics(lyr)
        target = [norm(w["text"]) for ws in lines for w in ws if len(norm(w["text"])) >= 3]
        hit = 0
        for t in target:
            if any(difflib.SequenceMatcher(None, t, h).ratio() >= 0.75 or (len(h) > len(t) and t in h) for h in heard):
                hit += 1
        rec_rows[r["tag"]] = round(hit / max(len(target), 1), 3)
        agg[(lg, r["lang"], r["variant"])].append(hit / max(len(target), 1))
(ARCH / "results/recall.json").write_text(json.dumps(rec_rows, indent=1))
print("\n| log | lang | variant | takes | ASR lyric recall (mean) |\n|---|---|---|---|---|")
for k, v in sorted(agg.items()):
    print(f"| {k[0].split('.')[0]} | {k[1]} | {k[2]} | {len(v)} | {np.mean(v):.2f} |")
