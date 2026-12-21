"""Supplement to note_fidelity.py (not a gate change): where are the remaining misses? Per sung note, the same pYIN f0
and middle-60 % window, split into vowel frames and consonant frames (phone types from the singer's duration dict:
dsdur/dsdict-<lang>.yaml), with (a) the share of the window covered by vowels and (b) the median deviation over the
vowel frames only. Answers: are the >15 c misses pitch errors on the sung vowel, or glides on consonants that fill a
short note's middle (RU words often put the next syllable's onset cluster inside a short note)?
Usage: python note_fidelity_vowels.py OUT.json LANG label=BUILD_DIR [...]
"""
import json, re, sys
from pathlib import Path
import librosa, numpy as np
SR, HOP = 16000, 160
# guide_singers_ru change: the vowel set comes from each build's own singer (logs/vocal.json), not always Awata.
SINGERS = Path("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers")
DIRS = {"Awata Weak v3": "Awata_Weak_DS_v3", "Oktyabrina_DS_v1.1": "Oktyabrina_DS_v1.1", "CHiAKi v1.8.1": "Chiaki"}
out, lang = Path(sys.argv[1]), sys.argv[2]
def vowel_set(build):
    S = SINGERS / DIRS[json.loads((build / "logs/vocal.json").read_text())["singer"]]
    return {m.group(1).strip('"') for l in open(S / f"dsdur/dsdict-{lang}.yaml", encoding="utf-8")
            if (m := re.match(r"\s*- \{symbol: ([^,]+), type: vowel\}", l))}
res = {}
for arg in sys.argv[3:]:
    lab, build = arg.split("=", 1); build = Path(build)
    vt = vowel_set(build)
    notes = json.loads((build / "openutau/vocal.phonemes.json").read_text())["notes"]
    kinds = [v["kind"] for v in json.loads((build / "logs/score.json").read_text())["vocal"]]
    phones = [(p["Phoneme"], p["PositionMs"] / 1000, (p["PositionMs"] + p["DurationMs"]) / 1000) for n in notes for p in n["phonemes"]]
    y, _ = librosa.load(build / "audio/vocal_dry.wav", sr=SR, mono=True)
    f0, _, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=SR, frame_length=1024, hop_length=HOP)
    f0 = np.where(vp >= 0.5, f0, np.nan)
    t = np.arange(len(f0)) * HOP / SR
    isv = np.zeros(len(f0), bool)
    for s, a, b in phones:
        if s in vt:
            isv[(t >= a) & (t < b)] = True
    rows = []
    for n, k in zip(notes, kinds):
        if k == "breath":
            continue
        a, b = n["note_ms"] / 1000, n["note_end_ms"] / 1000
        lo, hi = int((a + 0.2 * (b - a)) * SR / HOP), int((a + 0.8 * (b - a)) * SR / HOP)
        seg, vv = f0[lo:hi], isv[lo:hi]
        tgt = n["Tone"] + n.get("Tuning", 0) / 100
        cents = lambda x: float(np.median(1200 * np.log2(x / 440.0) + 6900 - 100 * tgt))
        allv = seg[~np.isnan(seg)]; vow = seg[vv & ~np.isnan(seg)]
        rows.append({"index": n["index"], "lyric": n["Lyric"], "dur_s": round(b - a, 3), "vowel_share": round(float(vv.mean()), 2),
                     "dev_all": round(cents(allv), 1) if len(allv) >= 3 else None,
                     "dev_vowel": round(cents(vow), 1) if len(vow) >= 3 else None})
    miss = [r for r in rows if r["dev_all"] is not None and abs(r["dev_all"]) > 15]
    vrows = [r for r in rows if r["dev_vowel"] is not None]
    s = {"notes": len(rows), "miss_all": len(miss), "within15_all": round(1 - len(miss) / len([r for r in rows if r["dev_all"] is not None]), 3),
         "miss_median_vowel_share": round(float(np.median([r["vowel_share"] for r in miss])), 2) if miss else None,
         "hit_median_vowel_share": round(float(np.median([r["vowel_share"] for r in rows if r not in miss])), 2),
         "vowel_notes": len(vrows), "within15_vowel_frames": round(float(np.mean([abs(r["dev_vowel"]) <= 15 for r in vrows])), 3),
         "p95_abs_dev_vowel": round(float(np.percentile([abs(r["dev_vowel"]) for r in vrows], 95)), 1)}
    res[lab] = {"summary": s, "rows": rows}
    print(lab, json.dumps(s), flush=True)
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
