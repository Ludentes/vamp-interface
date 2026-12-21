"""K=2 vs K=3 per song, paired by seed, and the pre-registered decision rule (progress.md, *Pre-registered decision
rule*, committed in 5e595669 before any new take existed). Measures as guide_singers_ru/ace/scripts/summarize.py:
harness v1.4 kappa, word recall (GigaAM RU / Whisper EN), skipped lines, ringing, failed checks, hf_hnr_db (buzz);
note hits (score-note medians within 50 c); in-note c / vibrato share; guide-voice distance (MFCC distance of the
separated take vocal to the own guide's vocal); acc_sim (separated accompaniment vs the own guide's).
Usage: python summarize.py -> results/k_table.md, results/k_table.json, results/decision.json"""
import json, re, statistics as st, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCH / "scripts"))
import arms as AR  # noqa: E402

R = ARCH / "results"
ld = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else {}  # noqa: E731
NH, LK = ld("take_note_hits.json"), ld("guide_leak.json")
PM = {}
if (R / "take_pitch_motion.txt").exists():
    for ln in (R / "take_pitch_motion.txt").read_text().splitlines():
        m = re.match(r"(\S+)\s+\S+\s+runs=\s*(\d+) in-note std cents med=\s*([\d.]+).*share>0.5: ([\d.]+)", ln)
        if m:
            PM[m.group(1)] = (float(m.group(3)), float(m.group(4)))


def per_take(arm):
    out = {}
    for s, lab, audio, hj in AR.takes(arm):
        r = {"seed": s, "audio": str(audio)}
        if hj.exists():
            j = json.loads(hj.read_text()); D = j["dims"]; ch = j["gates"]["checks"]
            r.update(kappa=D["melody"]["dtw_kappa"], recall=D["intelligibility"]["word_recall"],
                     skipped=D["completeness"]["skipped_lines"], ring=ch["metallic_ringing"].get("value"),
                     hnr=ch["metallic_buzz"].get("value"), clicks=ch["clicks"].get("value"),
                     start=ch["start_level"].get("value"),
                     failed=[k for k, v in ch.items() if v["tier"] in ("gate", "provisional") and not v["pass"]],
                     failed_gate=[k for k, v in ch.items() if v["tier"] == "gate" and not v["pass"]],
                     harness_version=j.get("version"))
        if lab in NH:
            r["hits"] = NH[lab]["hit_share"]
        if lab in PM:
            r["motion"], r["vib"] = PM[lab]
        if isinstance(LK.get(lab), dict):
            r["guide_dist"], r["acc_sim"] = LK[lab].get("voc_mfcc_dist"), LK[lab].get("acc_sim")
        out[s] = r
    return out


def medv(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return st.median(v) if v else None


def fmt(x, f="{:.3f}"):
    return "-" if x is None else f.format(x)


def rule(k2, k3):
    """The pre-registered rule for one song. Returns (passes, details)."""
    seeds = sorted(set(k2) & set(k3))
    d = lambda k: [k3[s][k] - k2[s][k] for s in seeds]  # noqa: E731
    r2, r3 = [k2[s] for s in seeds], [k3[s] for s in seeds]
    det = {"n_seeds": len(seeds)}
    h2, h3 = medv(r2, "hits"), medv(r3, "hits")
    dh = d("hits")
    det["hits"] = {"K2": h2, "K3": h3, "seeds_not_worse(d>=-0.02)": sum(x >= -0.02 for x in dh), "d": dh}
    c1 = h3 >= h2 - 0.01 and sum(x >= -0.02 for x in dh) >= 5
    v2, v3 = medv(r2, "recall"), medv(r3, "recall")
    dr = d("recall")
    det["recall"] = {"K2": v2, "K3": v3, "seeds_not_worse(d>=-0.03)": sum(x >= -0.03 for x in dr), "d": dr}
    c2 = v3 >= v2 - 0.02 and sum(x >= -0.03 for x in dr) >= 5
    s2, s3 = sum(r["skipped"] for r in r2), sum(r["skipped"] for r in r3)
    det["skipped_total"] = {"K2": s2, "K3": s3}
    c3 = s3 < s2 or (s2 <= 2 and s3 <= s2 + 1)
    ring3 = medv(r3, "ring")
    g2, g3 = sum(bool(r["failed_gate"]) for r in r2), sum(bool(r["failed_gate"]) for r in r3)
    cl2, cl3 = (sum("clicks" in r["failed"] for r in rr) for rr in (r2, r3))
    det["guards"] = {"ring_med_K3": ring3, "takes_failing_a_gate": {"K2": g2, "K3": g3},
                     "clicks_failures": {"K2": cl2, "K3": cl3}}
    c4 = ring3 < 12 and g3 <= g2 + 1 and cl3 <= cl2 + 1
    da = d("acc_sim")
    det["acc_flag"] = {"d": da, "seeds_up": sum(x > 0 for x in da), "median_d": st.median(da),
                       "K2_seed_spread(max-min)": max(r["acc_sim"] for r in r2) - min(r["acc_sim"] for r in r2)}
    flag = sum(x > 0 for x in da) >= 7
    det["conditions"] = {"1_hits": c1, "2_recall": c2, "3_skipped": c3, "4_guards": c4}
    det["passes"], det["acc_flag"]["raised"] = bool(c1 and c2 and c3 and c4), flag
    dh_hnr = d("hnr")
    det["buzz"] = {"hf_hnr_K2_med": medv(r2, "hnr"), "hf_hnr_K3_med": medv(r3, "hnr"), "d": dh_hnr,
                   "fails_K2": sum("metallic_buzz" in r["failed"] for r in r2),
                   "fails_K3": sum("metallic_buzz" in r["failed"] for r in r3)}
    return det


def main():
    data = {a: per_take(a) for a in AR.ARMS}
    hdr = ("| arm | n | note hits (min-max) | kappa | recall | skipped s1-s8 | ring dB | hf_hnr dB (buzz) | "
           "in-note c / vib | guide-voice dist | acc sim | failed checks (takes) |")
    lines = [hdr, "|" + "---|" * 12]
    for arm, d in data.items():
        rows = [d[s] for s in sorted(d)]
        hits = [r["hits"] for r in rows if "hits" in r]
        fails = {}
        for r in rows:
            for f in r.get("failed", []):
                fails[f] = fails.get(f, 0) + 1
        lines.append(f"| {arm} | {len(rows)} | {fmt(medv(rows, 'hits'))} ({min(hits):.3f}-{max(hits):.3f}) | "
                     f"{fmt(medv(rows, 'kappa'))} | {fmt(medv(rows, 'recall'))} | "
                     f"{','.join(str(r.get('skipped', '-')) for r in rows)} | {fmt(medv(rows, 'ring'), '{:.1f}')} | "
                     f"{fmt(medv(rows, 'hnr'), '{:.2f}')} | {fmt(medv(rows, 'motion'), '{:.1f}')} / "
                     f"{fmt(medv(rows, 'vib'), '{:.2f}')} | {fmt(medv(rows, 'guide_dist'), '{:.1f}')} | "
                     f"{fmt(medv(rows, 'acc_sim'))} | {', '.join(f'{k} {v}' for k, v in sorted(fails.items())) or 'none'} |")
    per = ["", "Per seed (note hits / recall / skipped / ring / hf_hnr / acc_sim):", ""]
    for arm, d in data.items():
        per.append(f"- {arm}: " + "; ".join(
            f"s{s} {r.get('hits', float('nan')):.3f}/{r.get('recall', float('nan')):.3f}/{r.get('skipped', '-')}/"
            f"{(r.get('ring') or float('nan')):.1f}/{(r.get('hnr') or float('nan')):.2f}/"
            f"{(r.get('acc_sim') or float('nan')):.3f}" for s, r in sorted(d.items())))
    dec = {song: rule(data[f"{song}_K2"], data[f"{song}_K3"]) for song in ("RU", "EN")}
    p = [dec[s]["passes"] for s in dec]
    f = [dec[s]["acc_flag"]["raised"] for s in dec]
    if all(p) and not any(f):
        outcome = "K=3 wins"
    elif any(p):
        outcome = "close/mixed"
    else:
        outcome = "K=2 stays"
    dec["outcome"] = outcome
    rl = ["", "## Rule (pre-registered)", ""]
    for song in ("RU", "EN"):
        x = dec[song]
        rl.append(f"- {song}: passes={x['passes']} conditions={x['conditions']}; hits K2 {fmt(x['hits']['K2'])} -> K3 "
                  f"{fmt(x['hits']['K3'])} ({x['hits']['seeds_not_worse(d>=-0.02)']}/8 seeds not worse); recall "
                  f"{fmt(x['recall']['K2'])} -> {fmt(x['recall']['K3'])} ({x['recall']['seeds_not_worse(d>=-0.03)']}/8);"
                  f" skipped {x['skipped_total']['K2']} -> {x['skipped_total']['K3']}; guards {x['guards']}; "
                  f"acc flag raised={x['acc_flag']['raised']} (up in {x['acc_flag']['seeds_up']}/8, median d "
                  f"{x['acc_flag']['median_d']:+.4f}, K2 spread {x['acc_flag']['K2_seed_spread(max-min)']:.4f}); "
                  f"buzz hf_hnr {x['buzz']['hf_hnr_K2_med']} -> {x['buzz']['hf_hnr_K3_med']}, fails "
                  f"{x['buzz']['fails_K2']} -> {x['buzz']['fails_K3']}")
    rl.append(f"\n**Outcome: {outcome}**\n")
    txt = "\n".join(lines) + "\n" + "\n".join(per) + "\n" + "\n".join(rl)
    (R / "k_table.md").write_text(txt)
    (R / "k_table.json").write_text(json.dumps(data, indent=1))
    (R / "decision.json").write_text(json.dumps(dec, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
