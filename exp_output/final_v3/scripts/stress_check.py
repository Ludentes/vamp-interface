"""Guide stress rules (exp_output/ace_stress/report.md): in each polysyllabic word the stressed syllable should have
the word's longest note (ties allowed), ideally the highest, on a beat; no held line-final note on an unstressed
syllable. Reads staged artifacts + the lyric file. Usage: stress_check.py NAME [NAME ...]"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402

for name in sys.argv[1:]:
    a = json.loads((REPO / f"exp_output/final_v3/staged/{name}/artifacts.json").read_text())
    ver, lang = name.split("_")[:2]
    L = staged.facts(REPO / f"data/song_spec/lyrics/umka.{ver}.{lang}.txt")
    notes = staged.surface_notes(L, a)
    meter = a["plan"]["meter"]
    n_words = longest = highest = on_beat = 0
    bad, end_bad = [], []
    for li, (line, _) in enumerate(notes):
        syl = {}  # syllable index -> [dur incl. melisma, max pitch, onset]
        cur = None
        for t, d, p, kind, si in line:
            if kind == "n":
                cur = si
                syl[si] = [d, p, t]
            elif kind == "_" and cur is not None:
                syl[cur][0] += d
                syl[cur][1] = max(syl[cur][1], p)
            else:
                cur = None
        Ln = L[li]
        words = {}
        for k, w in enumerate(Ln.word):
            words.setdefault(w, []).append(k)
        for w, ks in words.items():
            if len(ks) < 2 or not any(Ln.stressed[k] for k in ks):
                continue
            s = next(k for k in ks if Ln.stressed[k])
            n_words += 1
            ok_len = syl[s][0] >= max(syl[k][0] for k in ks) - 1e-9
            longest += ok_len
            highest += syl[s][1] >= max(syl[k][1] for k in ks)
            on_beat += staged.Metre(meter).weight(syl[s][2] / 2) >= 0.5   # eighths -> quarters
            if not ok_len:
                bad.append(f"l{li + 1} {'-'.join(Ln.tokens[k] for k in ks)}")
        last = max(syl)
        if not Ln.stressed[last] and syl[last][0] >= 3:
            end_bad.append(f"l{li + 1} {Ln.tokens[last]}")
    print(f"{name}: {n_words} polysyllabic words; stressed = longest {longest / n_words:.2f}, highest "
          f"{highest / n_words:.2f}, on a beat {on_beat / n_words:.2f}; held unstressed line ends {len(end_bad)}")
    if bad:
        print("   not longest:", "; ".join(bad))
    if end_bad:
        print("   held unstressed ends:", "; ".join(end_bad))
