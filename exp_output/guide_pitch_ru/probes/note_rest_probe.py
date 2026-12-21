"""Cause probe (CPU, no rendering): which sung notes does OpenUtau's DiffSinger pitch timeline mark as rest?

Re-implements the note_rest rule of DiffSingerUtils.PaddedNoteTimeline (OpenUtau src at
/home/newub/w/openutau/src/OpenUtau.Core/DiffSinger/DiffSingerUtils.cs): a non-"+" note is rest when none of the phones
overlapping its span is a vowel per the PITCH model's dictionary (dspitch/dsdict.yaml, loaded by DsPitch.LoadG2p); a
"+" extender copies the previous note's status. NotesForPitch keeps "+" extenders (extends >= 0), so empty "+" notes
are not dropped. Rest notes get their note_midi overwritten with a neighbour's pitch, so the model sings them off-score.
Cross-tabs rest status against P1's note-fidelity rows (|dev| > 15 cents).
Usage: python note_rest_probe.py BUILD_DIR FIDELITY_JSON LABEL [--vowels ru/x,ru/y]
"""
import json, re, sys
from pathlib import Path
SING = Path("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Awata_Weak_DS_v3")
build, fid, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
extra = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[4] == "--vowels" else set()

def types(p):
    t = {}
    for l in open(p, encoding="utf-8"):
        m = re.match(r"\s*- \{symbol: ([^,]+), type: (\w+)\}", l)
        if m:
            t[m.group(1).strip('"')] = m.group(2)
    return t

pt, dt = types(SING / "dspitch/dsdict.yaml"), types(SING / "dsdur/dsdict-ru.yaml")
isv = lambda s: s in ("AP", "SP") and False or pt.get(s) == "vowel" or s in extra
notes = json.loads((build / "openutau/vocal.phonemes.json").read_text())["notes"]
phones = [(p["Phoneme"], p["PositionMs"], p["PositionMs"] + p["DurationMs"]) for n in notes for p in n["phonemes"]]
rows = {r["index"]: r for r in json.loads(fid.read_text())[label]["rows"]}
rest, prev = {}, True
for n in notes:
    if n["Lyric"].startswith("+"):
        rest[n["index"]] = prev
    else:
        a, b = n["note_ms"], n["note_end_ms"]
        ph = [p for p in phones if p[2] > a + 1e-6 and p[1] < b - 1e-6]
        rest[n["index"]] = len(ph) == 0 or all(p[0] in ("AP", "SP") or not isv(p[0]) for p in ph)
    prev = rest[n["index"]]
sung = [i for i in rows if rows[i]["dev_cents"] is not None]
bad = {i for i in sung if abs(rows[i]["dev_cents"]) > 15}
rs = {i for i in sung if rest[i]}
print(f"{label}: sung notes {len(sung)}, off >15c {len(bad)}, marked rest {len(rs)}, both {len(bad & rs)}")
print(f"  off-score among rest notes: {len(bad & rs)}/{len(rs)}; among non-rest: {len(bad - rs)}/{len(set(sung) - rs)}")
big = {i for i in bad if abs(rows[i]['dev_cents']) > 50}
print(f"  off >50c: {len(big)}, of which rest: {len(big & rs)}")
for i in sorted(rs | big):
    r = rows[i]
    print(f"   {i:3d} {r['lyric']:10s} tone {r['tone']} dev {r['dev_cents']:+7.1f} rest={rest[i]}")
print("  pitch-dict vs RU duration-dict type mismatches on vowels:",
      {k: (pt.get(k), v) for k, v in dt.items() if k.startswith("ru/") and (v == "vowel") != (pt.get(k) == "vowel")})
