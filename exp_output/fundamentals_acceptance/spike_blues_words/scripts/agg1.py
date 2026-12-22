"""spike_blues_words: tables from results/p1_<song>.json (phase1.py). Usage: python3 agg1.py blues|jazz > results/p1_<song>.md"""
import json, sys, statistics as st
import numpy as np
song = sys.argv[1]; R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/results/"
d = json.load(open(R + f"p1_{song}.json")); W = d["words"]; runs = d["runs"]
seeds = [k for k in runs if k != "guide"]
def lines_cov(run, be):
    return {l["line"]: l["cov"] for l in runs[run]["lines"] if l["be"] == be}
nl = len({w["line"] for w in W})
print(f"## {song}: per-line coverage inside each line's own window (fuzzy WLCS, sim>=0.6)\n")
for be in ("gigaam", "whisper"):
    print(f"\n### {be}\n\n| line | text | guide | " + " | ".join(s.split('_')[-1] for s in seeds) + " | cover median | cover min |\n|---|---|---|" + "---|" * (len(seeds) + 2))
    for li in range(nl):
        txt = " ".join(w["ref"] for w in W if w["line"] == li)
        g = lines_cov("guide", be)[li]; cs = [lines_cov(s, be)[li] for s in seeds]
        print(f"| {li+1} | {txt} | {g:.2f} | " + " | ".join(f"{c:.2f}" for c in cs) + f" | {st.median(cs):.2f} | {min(cs):.2f} |")
    # overall (token-weighted recall)
    ntok = {li: sum(len(w["refs"]) for w in W if w["line"] == li) for li in range(nl)}
    tot = sum(ntok.values())
    def rec(run): return sum(lines_cov(run, be)[li] * ntok[li] for li in range(nl)) / tot
    print(f"\nwindowed recall (token-weighted): guide {rec('guide'):.3f}; covers " + " ".join(f"{rec(s):.2f}" for s in seeds) + f"; median {st.median(rec(s) for s in seeds):.3f}")
    print(f"lines with coverage <0.34 (skipped-like): guide {sum(1 for li in range(nl) if lines_cov('guide',be)[li]<0.34)}; covers median {st.median(sum(1 for li in range(nl) if lines_cov(s,be)[li]<0.34) for s in seeds)}")
# per word table
def wk(run, be):
    return {(w["line"], w["i"]): w["kept"] for w in runs[run]["words"] if w["be"] == be}
def feat(w):
    return w
def cmp_table(title, mask_fn):
    pass
be = "gigaam"
gk = wk("guide", be); ck = [wk(s, be) for s in seeds]
cover_rate = {k: np.mean([c[k] for c in ck]) for k in gk}
acou = {(a["line"], a["ref"]): a for a in runs["guide"]["acoustic"]}
rows = []
for w in W:
    k = (w["line"], [x for x in W if x["line"] == w["line"]].index(w))
    a = runs["guide"]["acoustic"][W.index(w)]
    rows.append(dict(w, key=k, g_kept=gk[k], c_rate=cover_rate[k], rms=a.get("rms_db"), hf=a.get("hf_share_db")))
print("\n## per-word table (GigaAM): guide kept (1/0), cover kept-rate over 8 seeds, features\n")
print("| line | word | pos | n_syl | dur s | longest note s | melisma | beat frac | stress syl | guide kept | cover kept rate | rms dB | 3-8k share dB |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['line']+1} | {r['ref']} | {r['pos']} | {r['nsyl_lyric']} | {r['dur_s']:.2f} | {r['longest_note_s']:.2f} | {'y' if r['melisma'] else ''} | {r['onset_beat_frac']} | {r['stress_idx']} | {r['g_kept']:.2f} | {r['c_rate']:.2f} | {r['rms']:.1f} | {r['hf']:.1f} |")
def grp(name, sel):
    s = [r for r in rows if sel(r)]
    if not s: return
    print(f"| {name} | {len(s)} | {np.mean([r['g_kept'] for r in s]):.2f} | {np.mean([r['c_rate'] for r in s]):.2f} | {np.mean([r['dur_s'] for r in s]):.2f} | {np.mean([r['rms'] for r in s]):.1f} | {np.mean([r['hf'] for r in s]):.1f} |")
print("\n## groups\n\n| group | n words | guide kept | cover kept rate | mean dur s | rms dB | 3-8k dB |\n|---|---|---|---|---|---|---|")
grp("all", lambda r: True)
for p in ("first", "mid", "last"): grp(f"position {p}", lambda r, p=p: r["pos"] == p)
grp("melisma word", lambda r: r["melisma"]); grp("no melisma", lambda r: not r["melisma"])
grp("dur >= 2 s", lambda r: r["dur_s"] >= 2); grp("dur 1-2 s", lambda r: 1 <= r["dur_s"] < 2); grp("dur < 1 s", lambda r: r["dur_s"] < 1)
grp("1 syllable", lambda r: r["nsyl_lyric"] == 1); grp("2 syllables", lambda r: r["nsyl_lyric"] == 2); grp("3+ syllables", lambda r: r["nsyl_lyric"] >= 3)
grp("off-beat onset (frac>0.01)", lambda r: r["onset_beat_frac"] > 0.01); grp("on-beat onset", lambda r: r["onset_beat_frac"] <= 0.01)
grp("guide lost", lambda r: r["g_kept"] < 0.5); grp("guide kept", lambda r: r["g_kept"] >= 0.5)
grp("cover rate < 0.5", lambda r: r["c_rate"] < 0.5); grp("cover rate >= 0.5", lambda r: r["c_rate"] >= 0.5)
print("\n## cause split (words)\n")
n = len(rows)
print(f"- guide lost (<0.5): {sum(r['g_kept']<0.5 for r in rows)} of {n}; cover lost-rate<0.5 among them: {np.mean([r['c_rate'] for r in rows if r['g_kept']<0.5]):.2f} kept")
print(f"- guide kept: {sum(r['g_kept']>=0.5 for r in rows)}; their cover kept rate {np.mean([r['c_rate'] for r in rows if r['g_kept']>=0.5]):.2f}")
tot_c = np.mean([r['c_rate'] for r in rows]); print(f"- mean cover word kept rate {tot_c:.3f}; mean guide {np.mean([r['g_kept'] for r in rows]):.3f}")
# point-biserial style correlations on cover rate
for f in ("dur_s", "longest_note_s", "rms", "hf", "nsyl_lyric", "syl_dur_mean_s"):
    x = np.array([r[f] for r in rows], float); y = np.array([r["c_rate"] for r in rows]); yg = np.array([r["g_kept"] for r in rows])
    print(f"- corr({f}, cover kept rate) = {np.corrcoef(x,y)[0,1]:.2f}; corr({f}, guide kept) = {np.corrcoef(x,yg)[0,1]:.2f}")
