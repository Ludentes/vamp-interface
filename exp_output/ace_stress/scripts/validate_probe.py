"""Validate the stress probe on sung audio whose note timing is known: the CHiAKi (DiffSinger) dry vocal stems of
the umka v2 builds (exp_output/ace_cover/guides/build_{ru_t12,en_t8}, flat 65 bpm, read-only).

Ground truth per word comes from the build's score log (logs/score.json): syllable length = sum of its notes
(a 'word' or 'cont' note starts a syllable, 'melisma' extends it). We check
  * onset error: probe syllable onset vs score onset (after removing the median offset);
  * prominence: probe dur-argmax / combo-argmax vs the score's longest syllable, on words where the longest
    syllable is unique (>= 1.3x the next), i.e. the probe must find the long note;
  * how often the score's long note is the lexically stressed syllable (context, not a probe property).
Also probes the cover guides rendered for the melody test (guides/*.flac with *_score.json) when present.
Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/validate_probe.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import probe  # noqa: E402


def truth_from_score(score_log: Path, bpm: float):
    d = json.loads(score_log.read_text())
    voc = d["vocal"]
    out = []
    for w in d["words"]:
        sylls = []
        for ni in w["notes"]:
            v = voc[ni]
            if v["kind"] in ("word", "cont") or not sylls:
                sylls.append([v["onset_q"] * 60 / bpm, v["dur_q"] * 60 / bpm])
            else:
                sylls[-1][1] += v["dur_q"] * 60 / bpm
        out.append({"text": w["text"], "stress": w["stress"], "sylls": sylls, "line": w["line"]})
    return out


def compare(res, truth, name):
    words = res["words"]
    # match probe words to truth words in order by text
    ti = 0
    pairs = []
    for w in words:
        hit = next((j for j in range(ti, min(ti + 6, len(truth))) if truth[j]["text"].endswith(w["word"])), None)
        if hit is None:
            continue
        pairs.append((w, truth[hit]))
        ti = hit + 1
    errs = []
    if not pairs:
        return {"name": name, "words_matched": 0}, []
    for w, t in pairs:
        for s, ts in zip(w["sylls"], t["sylls"]):
            errs.append(s["t0"] - ts[0])
    off = float(np.median(errs)) if errs else 0.0
    abs_err = np.abs(np.array(errs) - off)
    n_long = hit_dur = hit_combo = long_is_stress = 0
    rows = []
    for w, t in pairs:
        if w["low_conf"] or len(t["sylls"]) != w["n_syll"]:
            continue
        durs = [x[1] for x in t["sylls"]]
        order = np.argsort(durs)[::-1]
        if durs[order[0]] < 1.3 * durs[order[1]]:
            continue
        n_long += 1
        g = int(order[0])
        hit_dur += w["pred_dur"] == g
        hit_combo += w["pred_combo"] == g
        long_is_stress += g == t["stress"]
        rows.append({"word": w["word"], "score_durs": [round(x, 2) for x in durs],
                     "probe_durs": [s["dur"] for s in w["sylls"]], "long": g, "pred_dur": w["pred_dur"],
                     "pred_combo": w["pred_combo"]})
    summ = {"name": name, "words_matched": len(pairs), "conf": sum(not w["low_conf"] for w, _ in pairs),
            "onset_offset_s": round(off, 3), "onset_abs_err_median_s": round(float(np.median(abs_err)), 3),
            "onset_abs_err_p90_s": round(float(np.percentile(abs_err, 90)), 3),
            "onset_within_100ms": round(float(np.mean(abs_err < 0.1)), 3),
            "words_with_unique_long_note": n_long, "probe_dur_finds_long_note": hit_dur,
            "probe_combo_finds_long_note": hit_combo, "long_note_is_lexical_stress": long_is_stress}
    return summ, rows


def main():
    out = {}
    for lang, b in (("ru", "build_ru_t12"), ("en", "build_en_t8")):
        bd = REPO / "exp_output/ace_cover/guides" / b
        res = probe.probe_file(bd / "audio/vocal_dry.wav", REPO / f"data/song_spec/lyrics/umka.v2.{lang}.txt", dry=True)
        bpm = json.loads((bd / "logs/score.json").read_text())["bpm"]
        summ, rows = compare(res, truth_from_score(bd / "logs/score.json", bpm), f"chiaki_{lang}_dry")
        out[summ["name"]] = {"summary": summ, "rows": rows}
        print(json.dumps(summ, ensure_ascii=False))
        # same stem through the separator path (as ACE takes are measured), to see the separation cost
        res2 = probe.probe_file(bd / "audio/vocal_dry.wav", REPO / f"data/song_spec/lyrics/umka.v2.{lang}.txt", dry=False)
        summ2, rows2 = compare(res2, truth_from_score(bd / "logs/score.json", bpm), f"chiaki_{lang}_sep")
        out[summ2["name"]] = {"summary": summ2, "rows": rows2}
        print(json.dumps(summ2, ensure_ascii=False))
    gdir = HERE.parent / "guides"
    for sj in sorted(gdir.glob("*_score.json")) if gdir.exists() else []:
        g = json.loads(sj.read_text())
        for kind, wav in (("vocal", g.get("vocal_wav")), ("mix", g.get("guide_flac"))):
            if not wav or not Path(wav).exists():
                continue
            res = probe.probe_file(wav, g["lyrics"], dry=(kind == "vocal"))
            summ, rows = compare(res, truth_from_score(Path(g["score_log"]), g["bpm"]), f"{sj.stem}_{kind}")
            out[summ["name"]] = {"summary": summ, "rows": rows}
            print(json.dumps(summ, ensure_ascii=False))
    (HERE.parent / "results").mkdir(exist_ok=True)
    (HERE.parent / "results/probe_validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
