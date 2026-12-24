"""1 double credit; 2 prototype of two fixes (softness kept in the vowel; every sound of the heard words around the piece must be explained), without touching the repo code: which rescues of the real takes stay."""
import sys, json, collections, re; sys.path.insert(0, ".")
from pathlib import Path
from scripts.music_eval import sounds as S
from scripts.music_eval.textnorm import marked_lines, normalise as N, recall
def t(L, h): r = S.compare(L, N(h, "ru"), "ru"); print(L, "|", h, "->", r)
print("== double credit"); t(["вот пл+од и пл+от"], "вот плот и"); t(["мы ст+о-им т+ут", "до-м+а ст+о-ят"], "мы стоят тут дома"); t(["б+у-дит д+ом", "б+у-дет м+ир"], "будет дом мир"); t(["г+од пр+о-шёл", "м+и-мо и г+од"], "гот прошёл год мимо")
print("== prototype")
src = Path("scripts/music_eval/sounds.py").read_text().replace("from .textnorm", "from scripts.music_eval.textnorm")
soft = src.replace('"я": "A", "о": "O", "ё": "O"', '"я": "Ä", "о": "O", "ё": "Ö"').replace('"е": "EO"', '"е": "EÖ"').replace('"ю": "U"}   #', '"ю": "Ü"}   #').replace('"я": "ia", "э": "iy", "е": "i", "ё": "O"', '"я": "iä", "э": "iy", "е": "i", "ё": "Ö"').replace('"у": "U", "ю": "U"}\nVOWELS', '"у": "U", "ю": "Ü"}\nVOWELS')
soft = soft.replace("            v = s | r if not known else (s if i == stress else r)\n", """            if c == "я" and i == len(w) - 1: r = {"ä"}
            if c == "я" and i < len(w) - 1: r = {"i"}
            if prev and prev in "жшцчщ": s, r = ({{"Ä": "A", "Ö": "O", "Ü": "U", "ä": "a"}.get(x, x) for x in q} for q in (s, r))
            v = s | r if not known else (s if i == stress else r)
""")
assert soft.count("Ä") >= 2
whole = "        if not whole or (i1 - i0 <= 2 and not (before and after)):\n"; assert whole in soft
both = soft.replace(whole, "        lo, hi = owner[hit[0]], owner[hit[-1]]; mset = {x for x in m if x is not None}\n        if any(lo <= owner[q] <= hi and q not in mset for q in range(len(B))): continue\n" + whole)
M = {}
for n, s in (("soft", soft), ("both", both)): ns = {"__name__": n}; exec(compile(s, n, "exec"), ns); M[n] = ns["compare"]
M["now"] = S.compare
for a, b in [("л+ук","люк"),("л+ес","лос"),("р+ад","ряд"),("м+ать","мять"),("н+ос","нёс"),("т+от","тёт"),("не-д+е-ля","недели"),("и-ст+о-ри-я","истории"),("п+ес-ня","песни"),("фл+еш-ки","флэшки"),("вс+ё","все"),("д+е-ло","дела"),("ча-с+ы","чесы")]: print(a, b, {k: bool(f([f"вот {a} там"], N(f"вот {b} там", "ru"), "ru")["same_sound_words"]) for k, f in M.items()})
tot = {k: collections.Counter() for k in M}
for g in ("jazz", "blues", "en"):
    for p in sorted((Path("exp_output/number_guide/rounding") / g / "results/harness").glob("*_s*.json")):
        d = json.loads(p.read_text()); L = marked_lines(d["lyrics"])
        for a in d["dims"]["intelligibility"]["asr"].values():
            for k, f in M.items(): tot[k].update((g, w) for w in f(L, a["hyp"].split(), d["lang"])["same_sound_words"])
for k in sorted(set().union(*tot.values())): print(k, {m: tot[m][k] for m in tot})
