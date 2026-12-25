"""One line per seed: words heard, notes, failed checks and the genre judge's margin (own genre minus the best other) for the three English takes."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1]
j = json.loads((R / "results/genre_en.json").read_text())
print(list(json.loads((R / "results/harness/en_rock_s1.json").read_text())["dims"]["intelligibility"]))
for s in range(1, 9):
    for g in ("rock", "pop", "bossa"):
        d = json.loads((R / f"results/harness/en_{g}_s{s}.json").read_text()); i, m = d["dims"]["intelligibility"], d["dims"]["melody"]
        c = j[f"en_{g}_s{s}"]; margin = c[g] - max(v for k, v in c.items() if k != g)
        words = {k: v for k, v in i.items() if k in ("recall", "word_recall", "missing", "missing_words", "lost_words")}
        notes = {k: v for k, v in m.items() if "right" in k or "within" in k or "chroma" in k}
        print(s, g, words, {k: v for k, v in list(notes.items())[:3]}, "FAILED", d["gates"]["failed"], f"{margin:+.3f}")
