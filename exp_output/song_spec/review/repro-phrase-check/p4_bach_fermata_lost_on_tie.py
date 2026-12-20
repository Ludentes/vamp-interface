"""Counts Bach chorale soprano fermatas that phrase_corpus.chorales never sees: fermata on a tie-continuation note (merged away by merge_ties) or after the last kept fermata."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from music21 import corpus, expressions
from scripts.music_spec import phrase_corpus as pc

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 400
chord_skips = 0
seen = lost_tie = total = trailing_notes = songs = meters = 0
from collections import Counter
mc = Counter()
for s in corpus.chorales.Iterator():
    if songs >= LIMIT:
        break
    try:
        sop = s.parts[0]
    except Exception:
        continue
    songs += 1
    for x in sop.recurse().notes:
        if any(isinstance(e, expressions.Fermata) for e in x.expressions):
            total += 1
            if x.tie is not None and x.tie.type in ("stop", "continue"):
                lost_tie += 1
    try:
        items = pc.merge_ties(sop)
    except AttributeError:
        chord_skips += 1
        continue
    seen += sum(1 for it in items if it[3].isNote and any(isinstance(e, expressions.Fermata) for e in it[3].expressions))
    ts = sop.recurse().getElementsByClass("TimeSignature")
    mc[ts[0].ratioString if ts else None] += 1
print("chorales skipped because the soprano holds a chord:", chord_skips)
print(f"chorales {songs}: soprano fermatas {total}, seen as phrase ends {seen}, on tie-stop notes (lost) {lost_tie}")
print("metres:", mc.most_common())
