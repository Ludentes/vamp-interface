# Shows: Spec.bar_at(t) returns the PREVIOUS bar for an exact barline t, so every downbeat after bar 1 gets metric weight 0.5, not 1.0.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft
from scripts.music_spec.score_spec import score
for p in ["data/song_spec/reference/silent_night.abc", "data/song_spec/drafts/claude/en_A.abc"]:
    s = load_draft(p)
    starts = [b[0] for b in s.bars[:4]]
    print(p, s.bars[:3])
    print("  bar_at(start of bars 1..4):", [s.bar_at(t)[0] for t in starts])
    print("  metric_weight at bar starts:", [s.metric_weight(t) for t in starts])
    dbs = [n for n in s.notes if any(abs(n.onset - b[0]) < 1e-9 for b in s.bars)]
    print("  notes on a barline:", len(dbs), "of which weight 1.0:", sum(s.metric_weight(n.onset) == 1.0 for n in dbs))
