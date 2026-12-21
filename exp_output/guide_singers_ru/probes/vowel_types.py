"""Vowel typing of every ru/* symbol across a DiffSinger voicebank's dictionaries: the duration dictionary the
phonemizer uses (dsdur/dsdict-ru.yaml, else dsdur/dsdict.yaml), the pitch model's (dspitch/dsdict.yaml) and the
variance model's (dsvariance/dsdict.yaml). A symbol that is a vowel for the phonemizer but not for the pitch or
variance model makes notes sung on it rests there (the Awata bug, guide_pitch_ru). Also lists the phonemizer's
replacements (base G2P -> model symbols) for RU.
Usage: python vowel_types.py SINGER_DIR [SINGER_DIR ...]"""
import re
import sys
from pathlib import Path


def load(p: Path) -> dict:
    if not p.exists():
        return {}
    out = {}
    for m in re.finditer(r"\{\s*symbol:\s*([^,\s]+)\s*,\s*type:\s*(\w+)\s*\}", p.read_text(encoding="utf-8-sig")):
        out[m.group(1)] = m.group(2)
    if not out:  # block style
        cur = None
        for ln in p.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"\s*-?\s*symbol:\s*(\S+)", ln)
            if m:
                cur = m.group(1)
            m = re.match(r"\s*type:\s*(\w+)", ln)
            if m and cur:
                out[cur] = m.group(1); cur = None
    return out


for d in map(Path, sys.argv[1:]):
    dur = d / "dsdur/dsdict-ru.yaml"
    if not dur.exists():
        dur = d / "dsdur/dsdict.yaml"
    dicts = {"dur": load(dur), "pitch": load(d / "dspitch/dsdict.yaml"), "variance": load(d / "dsvariance/dsdict.yaml")}
    print(f"## {d.name}  (dur dict {dur.relative_to(d)}; sizes " + ", ".join(f"{k} {len(v)}" for k, v in dicts.items()) + ")")
    ru = sorted({s for v in dicts.values() for s in v if s.startswith("ru/")})
    mism = []
    for s in ru:
        t = {k: dicts[k].get(s, "-") for k in dicts}
        isv = {k: (v == "vowel") for k, v in t.items() if v != "-"}
        if len(set(isv.values())) > 1:
            mism.append((s, t))
    vow = [s for s in ru if dicts["dur"].get(s) == "vowel"]
    print("ru vowels (dur):", " ".join(vow))
    print("vowel-type mismatches:", "none" if not mism else "")
    for s, t in mism:
        print(f"  {s}: " + ", ".join(f"{k}={v}" for k, v in t.items()))
    missing = {k: [s for s in dicts["dur"] if s.startswith("ru/") and dicts[k] and s not in dicts[k]] for k in ("pitch", "variance")}
    for k, v in missing.items():
        if v:
            print(f"  ru symbols missing from {k} dict: {' '.join(v)}")
    print()
