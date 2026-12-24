"""Every rescue in the real rounding takes, with the heard text around it; and a negative control: the same hypotheses with the
lyric of this song but the place-scrambled hypothesis (lines of words shuffled)."""
import sys, json, random, collections; sys.path.insert(0, ".")
from pathlib import Path
from scripts.music_eval import sounds as S
from scripts.music_eval.textnorm import marked_lines, lyric_lines, normalise, recall
R = Path("exp_output/number_guide/rounding"); cnt = collections.defaultdict(list); bad = 0
for g in ("jazz", "blues", "en"):
    for p in sorted((R / g / "results/harness").glob("*_s*.json")):
        d = json.loads(p.read_text()); L = marked_lines(d["lyrics"]); ref = [w for l in lyric_lines(d["lyrics"]) for w in normalise(l, d["lang"])]
        assert [w for l in L for w, *_ in S._ref_words(l, d["lang"])] == ref
        for n, a in d["dims"]["intelligibility"]["asr"].items():
            h = a["hyp"].split(); r = S.compare(L, h, d["lang"])
            n_ok = round(recall(ref, h), 3); assert n_ok == a["word_recall"], (p, n_ok, a["word_recall"])
            if abs((r["word_recall_sound"] - n_ok) - len(r["same_sound_words"]) / len(ref)) > .002: bad += 1
            c = collections.Counter(r["same_sound_words"]); q = S.Counter(ref)
            for w in c: cnt[g, w].append((p.stem, n, " ".join(h)))
            print(g, p.stem, n, n_ok, "->", r["word_recall_sound"], r["same_sound_words"], "| still lost:", [w for w in (collections.Counter(r["lost_words"]) - c)])
print("arithmetic mismatches", bad); print("== rescued words")
import difflib
for (g, w), v in sorted(cnt.items()):
    s, n, h = v[0]; near = difflib.get_close_matches(w, h.split(), 3, .4); print(g, w, len(v), s, n, "near:", near)
