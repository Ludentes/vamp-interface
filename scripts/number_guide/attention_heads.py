"""What does every lyric-attention head look at? For one trace: which heads follow the sung words, which stare at one token.

  <python with torch> scripts/number_guide/attention_heads.py TRACE_DIR SCORE_JSON [OUT_JSON]
The score's clock starts before the cover's (the guide's intro is trimmed), so times are shifted to the cover's first sung note (first_note_s of
the guide JSON). Forgetting this made the alignment heads look broken.
follow = mean attention on the word being sung, minus the same head's attention on that word when OTHER words are sung (the control; a head
that always looks at one place scores 0). lift = attention on a word while it is sung, divided by the head's average on that word over the song;
right_word = share of sung words that have the highest lift at their own time, so a constant stare at one word cannot win. stare = the largest attention any one token gets averaged over the whole song.
Uses the full-song attention of the step the trace kept (full_step; the first step we run. Traces older than 2026-12-24 02:00 kept the third).
"""
import json, re, sys
from pathlib import Path
import torch
D = Path(sys.argv[1]); T = torch.load(D / "trace.pt", weights_only=False); S = json.load(open(sys.argv[2])); V = S["vocal"]; bpm = S["bpm"]
s = T["str_lyrics"]; names = s + ["<timbre>"] + T["str_qwen3_06b"]; G = json.load(open(json.loads((D / "check.json").read_text())["take"])); G = json.load(open(G["guide"])); OFF = min(v["onset_q"] for v in V if v["kind"] != "breath") * 60 / bpm - G["first_note_s"]; print("score clock minus cover clock: %.3f s" % OFF); norm = lambda x: re.sub(r"[^а-яa-z]", "", x.replace("\u0301", "").lower().replace("э", "е").replace("ё", "е"))
W, i = [], next(k for k, x in enumerate(s) if "]" in x) + 1                    # walk the sung words and the tokens together
for w in S["words"]:
    ix, got = [], ""; want = norm(w["text"])
    while i < len(s) and len(got) < len(want):
        if s[i].startswith("["):                                               # a section mark: [a], [b]
            while "]" not in s[i]: i += 1
            i += 1; continue
        n = norm(s[i])
        if n or s[i] == "\u0301": ix.append(i); got += n
        i += 1
    while i < len(s) and s[i] == "\u0301": ix.append(i); i += 1
    assert got == want, (w["text"], got, i); a, b = V[w["notes"][0]], V[w["notes"][-1]]
    W.append((ix, a["onset_q"] * 60 / bpm - OFF, (b["onset_q"] + b["dur_q"]) * 60 / bpm - OFF, w["text"]))
FR = [slice(int(a * 12.5), max(int(a * 12.5) + 1, int(b * 12.5))) for _, a, b, _ in W]; rows = []
for l, w in sorted(T["xattn_full"].items()):
    w = w.float(); M = torch.stack([torch.stack([w[:, f][:, :, ix].sum(-1).mean(1) for f in FR]) for ix, *_ in W])     # [word looked at, word sung, head]
    n = len(W); on = M[range(n), range(n)].mean(0); off = (M.sum((0, 1)) - M[range(n), range(n)].sum(0)) / (n * (n - 1)); lift = M / M.mean(1, keepdim=True); right = (lift.argmax(0) == torch.arange(n)[:, None]).float().mean(0); lon = lift[range(n), range(n)].median(0).values
    mean = w.mean(1); top = mean.max(-1)
    for h in range(16): rows.append(dict(layer=l, head=h, on=round(float(on[h]), 3), off=round(float(off[h]), 4), follow=round(float(on[h] - off[h]), 3), right_word=round(float(right[h]), 2), lift=round(float(lon[h]), 1), stare=round(float(top.values[h]), 3), stare_token=int(top.indices[h]), stare_text=names[int(top.indices[h])]))
rows.sort(key=lambda r: -r["right_word"]); p = lambda r: print(r)
print("follow the words:"); [p(r) for r in rows[:14]]; print("the heads ACE's own lyric score reads:"); [p(r) for r in rows if (r['layer'], r['head']) in {(2, 6), (3, 10), (3, 11), (4, 3), (5, 8), (5, 9), (6, 8)}]; print("stare at one token:"); st = sorted(rows, key=lambda r: -r["stare"]); [p(r) for r in st[:14]]
from collections import Counter; print("favourite token of each of the 384 heads:", Counter((r["stare_token"], r["stare_text"]) for r in rows).most_common(12)); print("heads with right_word >= .5:", sum(r["right_word"] >= .5 for r in rows))
marks = [k for k, x in enumerate(s) if x == "\u0301"]; w = T["xattn_full"][2][4].float().mean(0); print("L2H4 on each stress mark:", [(k, s[k - 1], round(float(w[k]), 3)) for k in marks][:14], "sum", float(w[marks].sum()))
json.dump({"words": [dict(tokens=a, start=b, end=c, text=d) for a, b, c, d in W], "heads": rows}, open(sys.argv[3] if len(sys.argv) > 3 else D / "heads.json", "w"), ensure_ascii=False)
