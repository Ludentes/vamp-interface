"""Validation analysis: sensitivity (degradations), repeatability (re-encode, seeds), agreement (Whisper of the AAS
study, Kirill's ratings), and the baseline table. Reads exp_output/music_eval/results/*/ ; writes
results/validation_summary.json and prints markdown tables.

    bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/analyse_validation.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "exp_output/music_eval/results"

KEYS = [
    ("intelligibility", "word_recall"), ("intelligibility", "cer"),
    ("completeness", "skipped_lines"), ("completeness", "repeated_lines"), ("completeness", "garbled_lines"),
    ("completeness", "line_coverage_mean"),
    ("melody", "pitch_acc_50c"), ("melody", "pitch_acc_50c_transp"), ("melody", "chroma_acc_50c"),
    ("melody", "transpose_st"), ("melody", "onset_f1_100ms"), ("melody", "voicing_recall"),
    ("melody", "dtw_acc_transp"), ("melody", "dtw_chance_transp"), ("melody", "dtw_kappa"),
    ("structure", "longest_vocal_gap_s"), ("structure", "longest_dead_air_s"), ("structure", "vocal_gap_time_over_1p5s"),
    ("structure", "intro_s"), ("structure", "outro_s"), ("structure", "trailing_silence_s"), ("structure", "tail_fade_db"),
    ("start", "first_vocal_s"), ("start", "start_mix_rel_db_30"), ("start", "start_mix_rel_db_40"),
    ("start", "start_vocal_rel_db_40"), ("start", "start_onset_ratio_30"),
    ("register", "f0_median_midi"), ("register", "f0_p90_midi"),
    ("room", "decay_ms"), ("room", "tail_db"), ("room", "decay_ms_early"), ("room", "decay_ms_late"),
    ("room", "decay_late_minus_early_ms"),
    ("timbre", "hf_hnr_db"), ("timbre", "lf_hnr_db"), ("timbre", "flatness_4_8k"), ("timbre", "peak_ringing_db"),
    ("timbre", "hf_ratio_db"),
    ("artifacts", "clicks"),
    ("aesthetics", "songeval.mean"), ("aesthetics", "audiobox.PQ"), ("aesthetics", "audiobox.CE"),
]


def get(res, dim, key):
    cur = res["dims"].get(dim)
    for k in key.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur if isinstance(cur, (int, float)) else None


def load_dir(d):
    out = {}
    for p in sorted((RES / d).glob("*.json")):
        r = json.loads(p.read_text())
        out[r.get("label", p.stem)] = r
    return out


def fmt(x):
    if x is None:
        return "–"
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None, None, int(ok.sum())
    rho = spearmanr(a[ok], b[ok]).statistic
    rng = np.random.default_rng(0)
    bs = []
    idx = np.where(ok)[0]
    for _ in range(2000):
        s = rng.choice(idx, len(idx))
        if np.std(a[s]) > 0 and np.std(b[s]) > 0:
            bs.append(spearmanr(a[s], b[s]).statistic)
    return float(rho), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], int(ok.sum())


def table(rows, labels, keys):
    hdr = "| label | " + " | ".join(f"{d}.{k}" for d, k in keys) + " |"
    L = [hdr, "|" + "---|" * (len(keys) + 1)]
    for lb in labels:
        r = rows.get(lb)
        if r is None:
            continue
        L.append(f"| {lb} | " + " | ".join(fmt(get(r, d, k)) for d, k in keys) + " |")
    return "\n".join(L)


def main():
    summary = {}
    val = load_dir("validation")
    if val:
        print("## Sensitivity\n")
        groups = {
            "silence/drop/repeat": (["A_clean", "A_reencode_wav", "A_silence_6s", "A_silence_12s", "A_drop_line2", "A_repeat_line2"],
                                    [("structure", "longest_vocal_gap_s"), ("structure", "longest_dead_air_s"),
                                     ("completeness", "skipped_lines"), ("completeness", "repeated_lines"),
                                     ("completeness", "line_coverage_mean"), ("intelligibility", "word_recall")]),
            "reverb": (["A_clean", "A_reverb_low", "A_reverb_mid", "A_reverb_high", "A_reverb_late_mid", "A_reverb_late_high"],
                       [("room", "decay_ms"), ("room", "tail_db"), ("room", "decay_ms_early"), ("room", "decay_ms_late"),
                        ("room", "decay_late_minus_early_ms"), ("timbre", "hf_hnr_db"), ("timbre", "peak_ringing_db"),
                        ("intelligibility", "word_recall"), ("aesthetics", "audiobox.PQ"), ("aesthetics", "songeval.mean")]),
            "pitch/register": (["A_clean", "A_pitch_-3", "A_pitch_+3"],
                               [("register", "f0_median_midi"), ("register", "f0_p90_midi"), ("intelligibility", "word_recall")]),
            "metallic": (["A_clean", "A_ringmod_0.3", "A_ringmod_0.6", "A_comb_0.5", "A_comb_0.8"],
                         [("timbre", "hf_hnr_db"), ("timbre", "lf_hnr_db"), ("timbre", "flatness_4_8k"),
                          ("timbre", "peak_ringing_db"), ("timbre", "hf_ratio_db"), ("aesthetics", "audiobox.PQ"),
                          ("aesthetics", "songeval.mean")]),
            "clicks/noise": (["A_clean", "A_clicks_5", "A_clicks_20", "A_noise_20dB", "A_noise_10dB", "A_noise_0dB"],
                             [("artifacts", "clicks"), ("intelligibility", "word_recall"), ("timbre", "hf_hnr_db"),
                              ("structure", "longest_vocal_gap_s"), ("aesthetics", "audiobox.PQ"), ("aesthetics", "songeval.mean")]),
            "start / energy arc": (["A_clean", "A_intro_trimmed", "B_clean", "B_intro_plus10s", "B_intro_plus20s",
                                    "B_start_minus6dB", "B_start_minus10dB", "A_silence_6s"],
                                   [("start", k) for k in ("first_vocal_s", "start_mix_rel_db_30", "start_mix_rel_db_40",
                                                           "start_vocal_rel_db_40", "start_onset_ratio_30")]
                                   + [("structure", "longest_vocal_gap_s")]),
            "melody (base B, true score)": (["B_clean", "B_pitch_-12", "B_pitch_-3", "B_pitch_+3", "B_pitch_+12",
                                             "B_wrongscore_ru_s5", "B_wrongscore_en_S2", "B_stretch_1.08"],
                                            [("melody", k) for k in ("transpose_st", "pitch_acc_50c", "pitch_acc_50c_transp", "chroma_acc_50c",
                                                                     "onset_f1_100ms", "dtw_acc_transp", "dtw_chance_transp", "dtw_kappa")]),
        }
        for g, (labels, keys) in groups.items():
            print(f"### {g}\n\n" + table(val, labels, keys) + "\n")
        a, b = val.get("A_clean"), val.get("A_reencode_wav")
        if a and b:
            diffs = {f"{d}.{k}": (get(a, d, k), get(b, d, k)) for d, k in KEYS}
            summary["repeat_reencode"] = diffs
            print("### Repeatability: same audio re-encoded (fresh separation and ASR)\n")
            print("| metric | A_clean | re-encoded |\n|---|---|---|")
            for k, (x, y) in diffs.items():
                if x is not None or y is not None:
                    print(f"| {k} | {fmt(x)} | {fmt(y)} |")
            print()
    seeds = load_dir("ace_seeds")
    if seeds:
        print("## ACE seeds: spread within a setting (16 seeds each)\n")
        print("| metric | " + " | ".join(f"{g} mean ± sd" for g in ("full_en", "full_ru", "umka_en", "umka_ru")) + " |")
        print("|---|---|---|---|---|")
        spread = {}
        for d, k in KEYS:
            cells = []
            for g in ("full_en", "full_ru", "umka_en", "umka_ru"):
                v = [get(r, d, k) for lb, r in seeds.items() if lb.startswith(g)]
                v = [x for x in v if x is not None]
                cells.append(f"{np.mean(v):.3g} ± {np.std(v):.2g}" if v else "–")
                spread[f"{g}.{d}.{k}"] = [float(np.mean(v)), float(np.std(v))] if v else None
            if any(c != "–" for c in cells):
                print(f"| {d}.{k} | " + " | ".join(cells) + " |")
        summary["seed_spread"] = spread
        # agreement with the AAS study's Whisper recall (transformers large-v3 on the mix, per AAS line span)
        ref = {r["tag"]: r for r in csv.DictReader(open(ROOT / "exp_output/ace_aas/results/songs.csv"))}
        print("\n## Agreement with the AAS study (Whisper large-v3 on the mix, per AAS line span)\n")
        print("| group | n | ρ(our recall, AAS-study Whisper recall) [95% CI] | ρ(our recall, AAS dit_score) | ρ(our line coverage, AAS line_cov) |")
        print("|---|---|---|---|---|")
        agr = {}
        for g in ("full_en", "full_ru", "umka_en", "umka_ru", "all"):
            labs = [lb for lb in seeds if g == "all" or lb.startswith(g)]
            ours = [get(seeds[lb], "intelligibility", "word_recall") for lb in labs]
            cov = [get(seeds[lb], "completeness", "line_coverage_mean") for lb in labs]
            w = [float(ref[lb]["w_recall_mean"]) for lb in labs]
            ds = [float(ref[lb]["dit_score"]) for lb in labs]
            lc = [float(ref[lb]["line_cov_mean"]) for lb in labs]
            r1, r2, r3 = spearman(ours, w), spearman(ours, ds), spearman(cov, lc)
            agr[g] = {"recall_vs_whisper": r1, "recall_vs_dit": r2, "cov_vs_aas_cov": r3}
            f = lambda r: "–" if r[0] is None else f"{r[0]:+.2f} [{r[1][0]:+.2f}, {r[1][1]:+.2f}]"
            print(f"| {g} | {len(labs)} | {f(r1)} | {f(r2)} | {f(r3)} |")
        summary["agreement_aas"] = agr
        if any(get(r, "intelligibility", "word_recall") is not None and r["lang"] == "ru" for r in seeds.values()):
            print("\n## RU: GigaAM vs Whisper recall on the same clips\n")
            gg = [(r["dims"]["intelligibility"]["asr"].get("gigaam", {}).get("word_recall"),
                   r["dims"]["intelligibility"]["asr"].get("whisper", {}).get("word_recall"),
                   float(ref[lb]["w_recall_mean"])) for lb, r in seeds.items() if r["lang"] == "ru"]
            gg = [x for x in gg if None not in x]
            a_, b_, c_ = map(list, zip(*gg))
            print(f"n={len(gg)}; mean gigaam {np.mean(a_):.3f}, whisper {np.mean(b_):.3f}; "
                  f"ρ(gigaam, AAS-study whisper)={spearman(a_, c_)[0]:+.2f}, ρ(our whisper, AAS-study whisper)={spearman(b_, c_)[0]:+.2f}, "
                  f"ρ(gigaam, our whisper)={spearman(a_, b_)[0]:+.2f}")
    rated = load_dir("rated_packs")
    if rated:
        print("\n## Agreement with Kirill's ratings (pilot, n = 8 per pack)\n")
        out = {}
        for pack, d in (("winners", "winners-2026-12-20"), ("winners-sung", "winners-sung-2026-12-20")):
            rat = {r["id"]: r for r in csv.DictReader(open(ROOT / f"exp_output/song_spec/listening/{d}/ratings.csv"))}
            labs = [f"{pack}_L0{i}" for i in range(1, 9)]
            score = [float(rat[f"L0{i}"]["score (1-5)"].replace(",", ".")) for i in range(1, 9)]
            print(f"### {pack}\n\n| metric | ρ [95% bootstrap CI] |\n|---|---|")
            for dk in [("structure", "longest_vocal_gap_s"), ("structure", "longest_dead_air_s"), ("structure", "outro_s"),
                       ("structure", "tail_fade_db"), ("artifacts", "clicks"), ("timbre", "hf_hnr_db"),
                       ("room", "decay_ms"), ("register", "f0_p90_midi"),
                       ("aesthetics", "songeval.mean"), ("aesthetics", "audiobox.PQ"), ("aesthetics", "audiobox.CE")]:
                v = [get(rated.get(lb, {"dims": {}}), *dk) for lb in labs]
                v = [np.nan if x is None else x for x in v]
                r = spearman(v, score)
                out[f"{pack}.{dk[0]}.{dk[1]}"] = r
                print(f"| {dk[0]}.{dk[1]} | " + ("–" if r[0] is None else f"{r[0]:+.2f} [{r[1][0]:+.2f}, {r[1][1]:+.2f}]") + " |")
            print()
        summary["kirill"] = out
    base = load_dir("baseline")
    if base:
        print("## Baseline\n")
        labs = list(base)
        print(table(base, labs, [k for k in KEYS if k[0] != "completeness" or k[1] in ("skipped_lines", "repeated_lines")]))
        print("\nGates failed: " + "; ".join(f"{lb}: {', '.join(r['gates']['failed']) or 'none'}" for lb, r in base.items()))
    (RES / "validation_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
