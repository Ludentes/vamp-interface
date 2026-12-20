"""Score the RVC A/B round and build a blind-listening folder.

For every <ab_dir>/<lang>/rvc/<input>_<setting>_*.flac: metrics of the raw RVC output (clicks, 2-6 kHz energy, true peak,
and correlation with its input as a fail-open check), then metrics of its mastered version (postprocess.py output in
<ab_dir>/<lang>/master/). Blind copies go to <ab_dir>/blind/<lang>/<letter>.flac with the key in <ab_dir>/blind/KEY.json
(don't open it before listening).

Usage: uv run --with soundfile --with numpy --with scipy --with pyloudnorm python ab_eval.py <ab_dir> [--seed 7]
"""
import argparse
import glob
import json
import random
import shutil
import string
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from analyze_audio import analyze  # noqa: E402


def corr(a_path, b_path):
    a, _ = sf.read(a_path, always_2d=True)
    b, _ = sf.read(b_path, always_2d=True)
    a, b = a.mean(1), b.mean(1)
    n = min(len(a), len(b))
    return round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ab_dir")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ab = Path(a.ab_dir)
    rows, key = [], {}
    rng = random.Random(a.seed)
    for lang_dir in sorted(p for p in ab.iterdir() if p.is_dir() and p.name in ("en", "ru")):
        lang = lang_dir.name
        inputs = json.loads((lang_dir / "inputs.json").read_text())
        rvc_files = sorted(glob.glob(str(lang_dir / "rvc" / "*.flac")))
        letters = list(string.ascii_uppercase[: len(rvc_files)])
        rng.shuffle(letters)
        for f, letter in zip(rvc_files, letters):
            name = Path(f).name.rsplit("_", 1)[0]  # <input>_<setting>
            inp = name.split("_", 1)[0]
            raw = analyze(f)
            master = lang_dir / "master" / f"6_master_{name}.flac"
            m = analyze(str(master)) if master.exists() else None
            rows.append({"lang": lang, "variant": name, "blind": letter,
                         "corr_with_input": corr(f, inputs[inp]),
                         "rvc_clicks": raw["clicks"], "rvc_2_6k_db": raw["band_db_rel"]["2000-6000"],
                         "rvc_tp": raw["true_peak_dbtp"],
                         "master_clicks": m and m["clicks"], "master_2_6k_db": m and m["band_db_rel"]["2000-6000"],
                         "master_lufs": m and m["lufs"], "master_tp": m and m["true_peak_dbtp"]})
            if master.exists():
                dst = ab / "blind" / lang / f"{letter}.flac"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(master, dst)
                key[f"{lang}/{letter}"] = name
        for inp, path in inputs.items():  # input reference metrics
            r = analyze(path)
            rows.append({"lang": lang, "variant": f"INPUT:{inp}", "rvc_clicks": r["clicks"],
                         "rvc_2_6k_db": r["band_db_rel"]["2000-6000"], "rvc_tp": r["true_peak_dbtp"]})
    (ab / "ab_metrics.json").write_text(json.dumps(rows, indent=1))
    (ab / "blind").mkdir(exist_ok=True)
    (ab / "blind" / "KEY.json").write_text(json.dumps(key, indent=1))
    hdr = f"{'lang':4} {'variant':22} {'corr_in':>8} {'clicks':>6} {'2-6k':>6} {'TP':>6} | {'m.clicks':>8} {'m.2-6k':>6} {'LUFS':>6} {'m.TP':>6}"
    print(hdr)
    for r in rows:
        print(f"{r['lang']:4} {r['variant']:22} {str(r.get('corr_with_input', '')):>8} {r['rvc_clicks']:>6} "
              f"{r['rvc_2_6k_db']:>6} {r['rvc_tp']:>6} | {str(r.get('master_clicks', '')):>8} "
              f"{str(r.get('master_2_6k_db', '')):>6} {str(r.get('master_lufs', '')):>6} {str(r.get('master_tp', '')):>6}")


if __name__ == "__main__":
    main()
