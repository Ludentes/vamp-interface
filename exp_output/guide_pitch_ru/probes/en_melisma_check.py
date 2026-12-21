"""Do genuine EN melismas ("+" notes) hit the same issue? (a) fidelity of EN "+" notes in P1's pexp100/pexp60 guides,
(b) EN vowel typing in the pitch dict (dspitch/dsdict.yaml) vs the EN duration dict (dsdur/dsdict-en.yaml)."""
import json, re
from pathlib import Path
S = Path("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Awata_Weak_DS_v3")
def types(p):
    return {m.group(1).strip('"'): m.group(2) for l in open(p, encoding="utf-8")
            if (m := re.match(r"\s*- \{symbol: ([^,]+), type: (\w+)\}", l))}
pt, de = types(S / "dspitch/dsdict.yaml"), types(S / "dsdur/dsdict-en.yaml")
print("EN vowel-type mismatches pitch vs dur-en:",
      {k: (pt.get(k), v) for k, v in de.items() if k.startswith("en/") and (v == "vowel") != (pt.get(k) == "vowel")})
d = json.load(open("../guide_pitch_p1/results/note_fidelity_pexp100_pexp60.json"))
for lab in ("v3b_en_r1f_pexp100", "v3b_en_r1f_pexp60"):
    rows = [r for r in d[lab]["rows"] if r["dev_cents"] is not None]
    plus = [r for r in rows if r["lyric"].startswith("+")]
    ok = sum(abs(r["dev_cents"]) <= 15 for r in plus)
    print(f"{lab}: '+' notes {len(plus)}, within 15c {ok} ({ok/len(plus):.3f}); worst",
          sorted((round(r['dev_cents']) for r in plus), key=abs)[-3:])
