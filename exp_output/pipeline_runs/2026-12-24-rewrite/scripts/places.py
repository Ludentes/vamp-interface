"""How often is each rewritten place lost? A place is lost in a take when one of its words is missing there (words aligned along the
whole text) and does not only look lost. Usage: uvrun.sh python places.py CELL LINE:PHRASE ...   (repo root, PYTHONPATH=.)"""
import json, sys
from difflib import SequenceMatcher
from pathlib import Path
from scripts.music_eval.sounds import _ref_words
from scripts.music_eval.textnorm import marked_lines
R = Path(__file__).resolve().parents[1]; cell, places = sys.argv[1], sys.argv[2:]
rs = [json.loads((R / f"results/harness/{cell}_s{s}.json").read_text()) for s in range(1, 9)]
lang = rs[0]["lang"]; L = [[w for w, *_ in _ref_words(ln, lang)] for ln in marked_lines(rs[0]["lyrics"])]
start = [sum(map(len, L[:i])) for i in range(len(L))]; ref = [w for ln in L for w in ln]
print("| place | lost in takes | heard there instead |\n|---|---|---|")
for p in places:
    ln, ph = p.split(":"); ln = int(ln) - 1; ph = ph.split()
    at = next(i for i in range(len(L[ln])) if L[ln][i:i + len(ph)] == ph) + start[ln]; span = range(at, at + len(ph)); out = []
    for r in rs:
        q = r["dims"]["intelligibility"]; heard = q["asr"][q["primary"]]["hyp"].split(); same = list(q["same_sound_words"])
        ops = SequenceMatcher(None, ref, heard, autojunk=False).get_opcodes()
        got = {a + k for t, a, b, c, d in ops if t == "equal" for k in range(b - a)}
        miss = [ref[i] for i in span if i not in got]
        real = [w for w in miss if w not in same]
        if real:
            out.append(" ".join(" ".join(heard[c:d]) for t, a, b, c, d in ops if t != "equal" and a < span.stop and max(b, a + 1) > span.start) or "(nothing)")
    print(f"| {ln + 1}: {' '.join(ph)} | {len(out)} of 8 | {'; '.join(out)} |")
