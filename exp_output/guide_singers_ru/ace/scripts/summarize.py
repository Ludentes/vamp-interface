"""Per-arm table (as spike_no_voice/scripts/summarize.py): harness kappa, GigaAM recall, skipped lines, ringing, failed
checks; note hits (score-note medians within 50 c); in-note c / vibrato share; Awata distance (MFCC distance of the
separated take vocal to the Awata pexp60fixvib guide vocal); own-guide distance (same, to the take's own guide vocal);
acc sim (separated accompaniment vs the Awata guide's). Melody gate per seed vs AW_K2 (the production cell, = spike
A0): note hits >= AW_K2's lowest seed and recall >= AW_K2 same seed - 0.07.
Best K per guide: the K whose medians win more of (note hits, recall, fewer skipped lines total, kappa), ring must stay
under the 12 dB gate; tie -> higher note hits.
Usage: python summarize.py -> results/arms_table.md, results/arms_table.json, results/best_k.json"""
import json, re, statistics as st, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCH / "scripts"))
import arms as AR  # noqa: E402

R = ARCH / "results"
ld = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else {}  # noqa: E731
NH, LK, LO = ld("take_note_hits.json"), ld("guide_leak.json"), ld("guide_leak_own.json")
PM = {}
if (R / "take_pitch_motion.txt").exists():
    for ln in (R / "take_pitch_motion.txt").read_text().splitlines():
        m = re.match(r"(\S+)\s+\S+\s+runs=\s*(\d+) in-note std cents med=\s*([\d.]+).*share>0.5: ([\d.]+)", ln)
        if m:
            PM[m.group(1)] = (float(m.group(3)), float(m.group(4)))


def per_take(arm):
    out = {}
    for s, lab, audio, hj in AR.takes(arm):
        r = {"seed": s}
        if hj.exists():
            j = json.loads(hj.read_text()); D = j["dims"]; ch = j["gates"]["checks"]
            r.update(kappa=D["melody"]["dtw_kappa"], recall=D["intelligibility"]["word_recall"],
                     skipped=D["completeness"]["skipped_lines"], ring=ch["metallic_ringing"].get("value"),
                     failed=[k for k, v in ch.items() if v["tier"] in ("gate", "provisional") and not v["pass"]])
        if lab in NH:
            r["hits"] = NH[lab]["hit_share"]
        if lab in PM:
            r["motion"], r["vib"] = PM[lab]
        if isinstance(LK.get(lab), dict):
            r["awata_dist"], r["acc_sim"] = LK[lab].get("voc_mfcc_dist"), LK[lab].get("acc_sim")
        if isinstance(LO.get(lab), dict):
            r["own_dist"] = LO[lab].get("voc_mfcc_dist")
        out[s] = r
    return out


def med(rows, k, fmt="{:.3f}"):
    v = [r[k] for r in rows if r.get(k) is not None]
    return fmt.format(st.median(v)) if v else "-"


def medv(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return st.median(v) if v else None


def best_k(d2, d3):
    r2, r3 = list(d2.values()), list(d3.values())
    s = {2: 0, 3: 0}
    for k, hi in (("hits", True), ("recall", True), ("kappa", True)):
        a, b = medv(r2, k), medv(r3, k)
        if a is not None and b is not None and a != b:
            s[2 if (a > b) == hi else 3] += 1
    sk2, sk3 = sum(r.get("skipped", 0) for r in r2), sum(r.get("skipped", 0) for r in r3)
    if sk2 != sk3:
        s[2 if sk2 < sk3 else 3] += 1
    ok = {k: (medv(r, "ring") or 0) < 12 for k, r in ((2, r2), (3, r3))}
    cand = [k for k in (2, 3) if ok[k]] or [2, 3]
    if len(cand) == 1:
        return cand[0], s
    if s[2] != s[3]:
        return max(s, key=s.get), s
    return (2 if medv(r2, "hits") >= medv(r3, "hits") else 3), s


def main():
    arms = list(AR.ARMS)
    data = {a: per_take(a) for a in arms}
    a0 = data["AW_K2"]
    lo = min(r["hits"] for r in a0.values() if "hits" in r)
    lines = ["| arm | n | note hits (min-max) | kappa | recall | skipped s1-s4 | ring dB | in-note c / vib | "
             "Awata dist | own-guide dist | acc sim | melody gate | failed checks (takes) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, d in data.items():
        rows = [d[s] for s in sorted(d)]
        if not rows:
            continue
        gate = [("hits" in r and r["hits"] >= lo and "recall" in r and "recall" in a0.get(s, {})
                 and r["recall"] >= a0[s]["recall"] - 0.07) for s, r in d.items()]
        hits = [r["hits"] for r in rows if "hits" in r]
        fails = {}
        for r in rows:
            for f in r.get("failed", []):
                fails[f] = fails.get(f, 0) + 1
        lines.append(f"| {arm} | {len(rows)} | " + (f"{med(rows, 'hits')} ({min(hits):.3f}-{max(hits):.3f})" if hits else "-")
                     + f" | {med(rows, 'kappa')} | {med(rows, 'recall')} | "
                     f"{','.join(str(r.get('skipped', '-')) for r in rows)} | {med(rows, 'ring', '{:.1f}')} | "
                     f"{med(rows, 'motion', '{:.1f}')} / {med(rows, 'vib', '{:.2f}')} | {med(rows, 'awata_dist', '{:.1f}')} | "
                     f"{med(rows, 'own_dist', '{:.1f}')} | {med(rows, 'acc_sim')} | {sum(gate)}/{len(gate)} | "
                     f"{', '.join(f'{k} {v}' for k, v in sorted(fails.items())) or 'none'} |")
    per_seed = ["", "Per seed (note hits / recall / skipped / ring):", ""]
    for arm, d in data.items():
        per_seed.append(f"- {arm}: " + "; ".join(
            f"s{s} {r.get('hits', float('nan')):.3f}/{r.get('recall', float('nan')):.3f}/{r.get('skipped', '-')}/"
            f"{(r.get('ring') or float('nan')):.1f}" for s, r in sorted(d.items())))
    best = {}
    for g in ("AW", "OKB", "OKA"):
        k, sc = best_k(data[f"{g}_K2"], data[f"{g}_K3"])
        best[g] = {"K": k, "wins": sc}
    txt = ("\n".join(lines) + f"\n\nMelody gate per seed vs AW_K2: note hits >= AW_K2's lowest seed ({lo}) and recall "
           ">= AW_K2 same seed - 0.07.\n" + "\n".join(per_seed) + "\n\nBest K per guide (wins of hits/recall/kappa/"
           f"skipped, ring < 12 dB): {json.dumps(best)}\n")
    (R / "arms_table.md").write_text(txt)
    (R / "arms_table.json").write_text(json.dumps(data, indent=1))
    (R / "best_k.json").write_text(json.dumps(best, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
