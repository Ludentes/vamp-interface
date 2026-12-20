"""Prints Essen tunes whose every line ends off the 'strong' beat (weight < 0.75) with metre, beat and weight of each line-final note, to see why 15 % of corpus songs score share_final_strong = 0."""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from music21 import converter, corpus
from scripts.music_spec import phrase_corpus as pc

stem = sys.argv[1] if len(sys.argv) > 1 else "han2"
path = next(p for p in corpus.getComposer("essenFolksong") if Path(p).stem == stem)
text = Path(path).read_text(encoding="latin-1")
shown = 0
for tune in re.split(r"\n(?=X:)", text)[:200]:
    head = [l for l in tune.splitlines() if re.match(r"^[A-Z]:", l)]
    body = [l for l in tune.splitlines() if l.strip() and not re.match(r"^[A-Z]:", l) and not l.startswith("%")]
    if not body or not any(l.startswith("M:") and "none" not in l.lower() for l in head):
        continue
    try:
        s = converter.parse(tune, format="abc")
        items = pc.merge_ties(s)
        hdr = "\n".join(l for l in head if l[0] in "XMLK")
        counts = [len(pc.merge_ties(converter.parse(hdr + "\n" + line, format="abc"))) for line in body]
    except Exception:
        continue
    if sum(counts) != len(items):
        continue
    i, ends = 0, []
    for c in counts:
        g = [x for x in items[i:i + c] if x[2] is not None]
        i += c
        if g:
            n = g[-1][3]
            ends.append((n.getContextByClass("TimeSignature").ratioString, float(n.beat), pc.weight(n), g[-1][1]))
    if ends and all(w < 0.75 for _, _, w, _ in ends):
        print("\n".join(l for l in tune.splitlines() if l[:2] in ("M:", "L:", "K:") or l in body))
        print("  line ends (metre, beat, weight, dur q):", ends)
        shown += 1
        if shown >= 3:
            break
