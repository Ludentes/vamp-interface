"""Collect asr_*.json of every run into a table (per song and pooled per variant over songs of one language).
usage: python3 -I table.py [OUT.md]"""
import json, sys
from collections import defaultdict
from pathlib import Path
RUNS = Path(__file__).resolve().parents[1] / "runs"
rows = []
for v in sorted(RUNS.glob("*/*/variant.json")):
    run = v.parent
    meta = json.loads(v.read_text())
    r = {"song": run.parent.name, "name": run.name, "lang": meta["lang"], "median": meta.get("pitch_median"),
         "range": f'{meta.get("pitch_min")}-{meta.get("pitch_max")}'}
    for f in run.glob("asr_*.json"):
        d = json.loads(f.read_text())
        for asr, x in d.items():
            if isinstance(x, dict) and "lines" in x:
                tag = f.stem[4:]
                key = asr if tag == asr else tag
                r[key] = x
    rows.append(r)

def pooled(items, asr, lang):
    lines = [l for it in items if asr in it for l in it[asr]["lines"]]
    if not lines:
        return None
    s = {"cer": sum(min(l["char_errors"], l["chars"]) for l in lines) / sum(l["chars"] for l in lines)}
    if lang == "ru":
        n = sum(l["voiced"]["n"] for l in lines)
        s["vc"] = sum(l["voiced"]["voiced"] for l in lines) / n
        s["dv"] = sum(l["voiced"]["devoiced"] for l in lines) / n
    else:
        for k in ("final_cons", "plosive", "vowel"):
            b = sum(l["cons"][k][1] for l in lines)
            s[k] = sum(l["cons"][k][0] for l in lines) / max(1, b)
    return s

out = []
for lang in ("ru", "en"):
    by = defaultdict(list)
    for r in rows:
        if r["lang"] == lang:
            by[r["name"]].append(r)
    hdr = ("| variant | songs | G cer | G voiced | G devoiced | W cer | W voiced | W devoiced |" if lang == "ru" else
           "| variant | songs | G cer | G final | G plosive | G vowel | W cer | W final | W plosive | W vowel |")
    out += [f"\n### {lang.upper()} pooled over songs (G = GigaAM v4 CTC, W = Whisper large-v3; per-line clips)\n", hdr,
            "|" + "---|" * (hdr.count("|") - 1)]
    for name, items in sorted(by.items()):
        cells = [name, " ".join(f'{i["song"]}({i["median"]})' for i in items)]
        for asr in ("gigaam", "whisper"):
            s = pooled(items, asr, lang)
            ks = ("cer", "vc", "dv") if lang == "ru" else ("cer", "final_cons", "plosive", "vowel")
            cells += [f"{s[k]:.3f}" if s else "" for k in ks]
        out.append("| " + " | ".join(cells) + " |")
# per song
out.append("\n### Per song (GigaAM cer / Whisper cer; RU: GigaAM voiced rate; EN: GigaAM final-consonant rate)\n")
songs = sorted({r["song"] for r in rows})
names = sorted({r["name"] for r in rows})
out.append("| variant | " + " | ".join(songs) + " |")
out.append("|---|" + "---|" * len(songs))
for n in names:
    cells = [n]
    for sg in songs:
        it = [r for r in rows if r["song"] == sg and r["name"] == n]
        if not it:
            cells.append("")
            continue
        r = it[0]
        def capped(x):
            L = x.get("lines") if x else None
            return {"cer": round(sum(min(l["char_errors"], l["chars"]) for l in L) / sum(l["chars"] for l in L), 3)} \
                | x["summary"] if False else ({**x["summary"], "cer": round(sum(min(l["char_errors"], l["chars"]) for l in L) / sum(l["chars"] for l in L), 3)} if L else {})
        g = capped(r.get("gigaam"))
        w = capped(r.get("whisper"))
        extra = g.get("voiced_rate", g.get("final_cons", ""))
        cells.append(f'{g.get("cer", "")} / {w.get("cer", "")} / {extra} ({r["median"]})')
    out.append("| " + " | ".join(cells) + " |")
txt = "\n".join(out)
print(txt)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt + "\n")
