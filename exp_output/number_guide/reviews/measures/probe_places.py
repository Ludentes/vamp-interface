"""Where exactly is each rescued word found in the real takes? Copies compare()'s matching to print the place."""
import sys, json, collections; sys.path.insert(0, ".")
from pathlib import Path
from scripts.music_eval import sounds as S
from scripts.music_eval.textnorm import marked_lines
R = Path("exp_output/number_guide/rounding"); seen = collections.Counter()
for g in ("jazz", "blues", "en"):
    for p in sorted((R / g / "results/harness").glob("*_s*.json")):
        d = json.loads(p.read_text()); L = marked_lines(d["lyrics"]); lang = d["lang"]
        for n, a in d["dims"]["intelligibility"]["asr"].items():
            h = a["hyp"].split(); r = S.compare(L, h, lang); same = set(r["same_sound_words"])
            ref = [w for l in L for w in S._ref_words(l, lang)]; W = [w for w, *_ in ref]; A, sp, B, ow, st, en = [], [], [], [], set(), set()
            for k, (w, at, kn) in enumerate(ref):
                s = S._ru(w, at, kn, W[k-1] if k else "") if lang == "ru" else S._en(w); sp.append((len(A), len(A)+len(s))); A += s
            for k, w in enumerate(h):
                s = S._ru(w, None, False, h[k-1] if k else "") if lang == "ru" else S._en(w); st.add(len(B)); B += s; ow += [k]*len(s); en.add(len(B)-1)
            m = S._align(A, B)
            for k, (i0, i1) in enumerate(sp):
                hit = m[i0:i1]
                if W[k] not in same or None in hit or hit[-1]-hit[0] != i1-i0-1: continue
                o = [ow[x] for x in hit]; got = h[o[0]:o[-1]+1]
                if got == [W[k]]: continue
                bf = (i0 == 0 and hit[0] == 0) or (i0 and m[i0-1] == hit[0]-1); af = (i1 == len(A) and hit[-1] == len(B)-1) or (i1 < len(A) and m[i1] == hit[-1]+1)
                if not ((bf or hit[0] in st) and (af or hit[-1] in en)) or (i1-i0 <= 2 and not (bf and af)): continue
                seen[g, " ".join(W[max(0,k-2):k]) + " [" + W[k] + "] " + " ".join(W[k+1:k+3]), " ".join(h[max(0,o[0]-2):o[0]]) + " [" + " ".join(got) + "] " + " ".join(h[o[-1]+1:o[-1]+3])] += 1
for (g, a, b), c in sorted(seen.items()): print(f"{g} {c:2}  {a}   <-   {b}")
