"""spike_blues_words (d): lyric/melody fit. For every polysyllabic word: is the stressed syllable on a strong beat (beat 1 or 3 of the
4/4 bar, on the beat) and longer than the word's other syllables? Compared with the exact cover keep rate (GigaAM, agg3 logic).
Usage: python3 agg5.py blues|jazz"""
import json, sys
import numpy as np
song = sys.argv[1]
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"
b = {"blues": R + "blues/cover/builds/blues_ru_a1_tr1_pexp60fixvib", "jazz": R + "jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib"}[song]
sc = json.load(open(b + "/logs/score.json")); sw = {w["i"]: w for w in sc["words"]}
by = {}
for n in sc["vocal"]:
    if n["kind"] in ("word", "cont") and n["word"] >= 0: by.setdefault(n["word"], []).append(n)
p1 = json.load(open(R + f"spike_blues_words/results/p1_{'blues' if song=='blues' else 'jazz'}.json"))
sys.argv = ["x", song]
rows = []
for wi, ns in by.items():
    st = sw[wi]["stress"]
    if st is None or len(ns) < 2: continue
    n = ns[st]; others = [m for i, m in enumerate(ns) if i != st]
    beat = n["onset_q"] % 4
    strong = abs(beat - 0) < 0.02 or abs(beat - 2) < 0.02
    on_beat = abs(n["onset_q"] - round(n["onset_q"])) < 0.02
    longer = n["dur_q"] > max(m["dur_q"] for m in others) - 1e-6
    rows.append((wi, sw[wi]["text"], sw[wi]["line"], round(beat, 2), strong, on_beat, longer, n["dur_q"]))
print(f"## {song}: stressed syllable of {len(rows)} polysyllabic words")
print(f"- on a strong beat (1 or 3): {sum(r[4] for r in rows)}; on any beat: {sum(r[5] for r in rows)}; off-beat: {sum(not r[5] for r in rows)}")
print(f"- stressed note at least as long as the word's other notes: {sum(r[6] for r in rows)} of {len(rows)}")
print(f"- stressed on weak beat AND shorter than a sibling syllable: {sum((not r[4]) and (not r[6]) for r in rows)}")
print("- words with stress on off-beat or shorter:", [(r[1], r[3]) for r in rows if (not r[5]) or (not r[6])])
