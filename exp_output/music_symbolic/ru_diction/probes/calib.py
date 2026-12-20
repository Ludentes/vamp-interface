"""Metric calibration on whole files without line times: transcribe in 20 s chunks (GigaAM) or as one long-form
pass (Whisper), then score each lyric line against its best-matching transcript stretch (diction_metrics.locate).

    python -I calib.py --asr gigaam|whisper --lang ru --lyrics FILE.txt|--text "..." OUT.json AUDIO [AUDIO ...]
"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diction_metrics as dm
import asr_score


def lines_of(path):
    out = []
    for raw in open(path, encoding="utf-8").read().splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("lang:") or re.fullmatch(r"\[\w+\]", s):
            continue
        out.append(s.replace("+", "").replace("-", ""))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--asr", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--lyrics")
ap.add_argument("--text")
ap.add_argument("out")
ap.add_argument("audio", nargs="+")
a = ap.parse_args()
refs = lines_of(a.lyrics) if a.lyrics else [a.text]
res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
for f in a.audio:
    y = asr_score.load_audio16k(f)
    if a.asr == "whisper":
        hyp = asr_score.whisper_transcribe(y, a.lang)
    else:
        hyp = " ".join(asr_score.ASRS[a.asr](y[i:i + 20 * 16000], a.lang) for i in range(0, len(y), 20 * 16000))
    rows = dm.score_lines_in_text(a.lang, refs, hyp)
    res.setdefault(f, {})[a.asr] = {"summary": dm.summarise(a.lang, rows), "hyp": hyp, "lines": rows}
    print(Path(f).name, a.asr, res[f][a.asr]["summary"], flush=True)
Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
