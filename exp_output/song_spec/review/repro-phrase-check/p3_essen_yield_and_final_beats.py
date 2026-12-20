"""Counts Essen tunes the corpus builder keeps vs skips (and why), and tabulates the metre/beat of each phrase's last note."""
import collections
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from music21 import converter, corpus
from scripts.music_spec import phrase_corpus as pc

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 300
files = [p for p in corpus.getComposer("essenFolksong") if not Path(p).name.startswith("test")]
reasons = collections.Counter()
final = collections.Counter()
mism_examples = []
n = 0
for path in files:
    text = Path(path).read_text(encoding="latin-1")
    for tune in re.split(r"\n(?=X:)", text):
        if n >= LIMIT:
            break
        head = [l for l in tune.splitlines() if re.match(r"^[A-Z]:", l)]
        body = [l for l in tune.splitlines() if l.strip() and not re.match(r"^[A-Z]:", l) and not l.startswith("%")]
        meter = next((l[2:].strip() for l in head if l.startswith("M:")), "none")
        if not any(l.startswith("X:") for l in head):
            continue
        n += 1
        if not body:
            reasons["no body"] += 1; continue
        if meter.lower() == "none":
            reasons["meter none"] += 1; continue
        try:
            s = converter.parse(tune, format="abc")
            items = pc.merge_ties(s)
            hdr = "\n".join(l for l in head if l[0] in "XMLK")
            counts = [len(pc.merge_ties(converter.parse(hdr + "\n" + line, format="abc"))) for line in body]
        except Exception as e:
            reasons[f"exception {type(e).__name__}"] += 1; continue
        if sum(counts) != len(items):
            reasons["line split mismatch"] += 1
            tie_across = any(l.rstrip().endswith("-") for l in body)
            reasons["  of which a line ends with a tie '-'"] += tie_across
            if len(mism_examples) < 3:
                mism_examples.append((sum(counts), len(items), body[:3]))
            continue
        reasons["kept"] += 1
        i = 0
        for c in counts:
            g = [x for x in items[i:i + c] if x[2] is not None]
            i += c
            if g:
                last = g[-1][3]
                ts = last.getContextByClass("TimeSignature")
                final[(ts.ratioString if ts else None, round(float(last.beat), 2))] += 1
    if n >= LIMIT:
        break
print("tunes seen", n, dict(reasons))
for e in mism_examples:
    print("mismatch example: line-sum", e[0], "whole", e[1], e[2])
tot = sum(final.values())
print("phrase-final (metre, beat) top 15 of", tot)
for k, v in final.most_common(15):
    print(" ", k, v, f"{100*v/tot:.1f}%")
