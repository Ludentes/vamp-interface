"""spike_blues_words: per-word EXACT keep from stored hyps (multiset within the line window), then the loss decomposition:
a word is guide-clear if the guide's own window has it by either ASR (GigaAM or Whisper); cover keep = share of (8 seeds) that
have it by GigaAM (primary) -- also reported for 'either ASR'. Usage: python3 agg3.py blues|jazz [json] > ..."""
import json, sys, statistics as st
import numpy as np
song = sys.argv[1]; fn = sys.argv[2] if len(sys.argv) > 2 else f"p1_{song}.json"
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/results/"
d = json.load(open(R + fn)); W = d["words"]; runs = d["runs"]; seeds = [k for k in runs if k != "guide"]
def exact_keep(run, be):
    out = {}
    for l in runs[run]["lines"]:
        if l["be"] != be: continue
        pool = {}
        for t in l["hyp"].split(): pool[t] = pool.get(t, 0) + 1
        ws = [w for w in W if w["line"] == l["line"]]
        for i, w in enumerate(ws):   # words in order take from the pool (multiset)
            ok = 0
            for t in w["refs"]:
                if pool.get(t, 0) > 0: pool[t] -= 1; ok += 1
            out[(l["line"], i)] = ok / len(w["refs"])
    return out
G = {be: exact_keep("guide", be) for be in ("gigaam", "whisper")}
C = {be: [exact_keep(s, be) for s in seeds] for be in ("gigaam", "whisper")}
keys = [(w["line"], [x for x in W if x["line"] == w["line"]].index(w)) for w in W]
rows = []
for w, k in zip(W, keys):
    g_g, g_w = G["gigaam"][k], G["whisper"][k]
    cg = np.mean([c[k] for c in C["gigaam"]]); cw = np.mean([c[k] for c in C["whisper"]])
    rows.append(dict(w, k=k, g_g=g_g, g_w=g_w, c_g=cg, c_w=cw, g_clear=max(g_g, g_w), c_either=np.mean([max(a[k], b[k]) for a, b in zip(C["gigaam"], C["whisper"])])))
ntok = lambda r: len(r["refs"])
T = sum(ntok(r) for r in rows)
print(f"## {song}: exact per-word keep and loss decomposition ({len(rows)} words, {T} tokens)\n")
print("| line | word | guide GigaAM | guide Whisper | cover GigaAM rate | cover Whisper rate | dur s | pos | n_syl |\n|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['line']+1} | {r['ref']} | {r['g_g']:.1f} | {r['g_w']:.1f} | {r['c_g']:.2f} | {r['c_w']:.2f} | {r['dur_s']:.2f} | {r['pos']} | {r['nsyl_lyric']} |")
def tot(f): return sum(f(r) * ntok(r) for r in rows) / T
print(f"\nexact windowed recall: guide GigaAM {tot(lambda r: r['g_g']):.3f}, guide Whisper {tot(lambda r: r['g_w']):.3f}; covers GigaAM (mean over seeds) {tot(lambda r: r['c_g']):.3f}, Whisper {tot(lambda r: r['c_w']):.3f}")
print("\n### Loss decomposition for the covers (GigaAM, exact), share of all tokens\n")
print("| class | tokens | share of lyric | cover keep rate in class | lost share of lyric |\n|---|---|---|---|---|")
for name, sel in (("guide-clear (either ASR has it)", lambda r: r["g_clear"] >= 0.5), ("guide-unclear (neither ASR has it)", lambda r: r["g_clear"] < 0.5)):
    s = [r for r in rows if sel(r)]; n = sum(ntok(r) for r in s)
    rate = sum(r["c_g"] * ntok(r) for r in s) / max(n, 1)
    print(f"| {name} | {n} | {n/T:.2f} | {rate:.2f} | {n*(1-rate)/T:.3f} |")
print("\n### by line group (GigaAM exact cover keep rate vs guide-clear share)\n\n| lines | tokens | guide GigaAM | guide Whisper | cover GigaAM | cover Whisper |\n|---|---|---|---|---|---|")
lines = sorted({r["line"] for r in rows})
for li in lines:
    s = [r for r in rows if r["line"] == li]; n = sum(ntok(r) for r in s)
    f = lambda key: sum(r[key] * ntok(r) for r in s) / n
    print(f"| {li+1} | {n} | {f('g_g'):.2f} | {f('g_w'):.2f} | {f('c_g'):.2f} | {f('c_w'):.2f} |")
print("\n### lost-by-ACE words: guide clear (either ASR) but cover rate (GigaAM) < 0.5\n")
for r in rows:
    if r["g_clear"] >= 0.5 and r["c_g"] < 0.5: print(f"- line {r['line']+1} '{r['ref']}' dur {r['dur_s']:.2f}s pos {r['pos']} cover rate {r['c_g']:.2f} (Whisper {r['c_w']:.2f})")
print("\n### lost-in-guide words: neither guide ASR has it\n")
for r in rows:
    if r["g_clear"] < 0.5: print(f"- line {r['line']+1} '{r['ref']}' dur {r['dur_s']:.2f}s pos {r['pos']} n_syl {r['nsyl_lyric']} cover rate {r['c_g']:.2f}")
