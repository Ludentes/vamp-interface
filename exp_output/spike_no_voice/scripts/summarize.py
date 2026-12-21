"""Per-arm table for the spike: harness (kappa, GigaAM recall, skipped lines, ringing), note hits (score-note medians
within 50 c, take_note_hits.py), in-note motion / vibrato share (pitch_motion.py), Awata distance (MFCC distance of the
take's separated vocal to the A0 Awata guide vocal) and accompaniment similarity to the A0 guide (guide_leak.py), plus
the melody gate per seed against A0 (note hits within A0's seed range; recall not lower than A0's same seed by more
than 0.07; kappa reported, not gated: it penalises pitch motion).
Usage: python summarize.py [ARM ...]  -> results/arms_table.md, results/arms_table.json"""
import json, re, statistics as st, sys
from pathlib import Path
ARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCH / "scripts"))
import arms as AR  # noqa: E402

R = ARCH / "results"
NH = json.loads((R / "take_note_hits.json").read_text()) if (R / "take_note_hits.json").exists() else {}
LK = json.loads((R / "guide_leak.json").read_text()) if (R / "guide_leak.json").exists() else {}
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
        lk = LK.get(lab)
        if isinstance(lk, dict):
            r["awata_dist"], r["acc_sim"] = lk.get("voc_mfcc_dist"), lk.get("acc_sim")
        out[s] = r
    return out


def med(rows, k, fmt="{:.3f}"):
    v = [r[k] for r in rows if r.get(k) is not None]
    return fmt.format(st.median(v)) if v else "-"


def main():
    arms = sys.argv[1:] or list(AR.ARMS)
    data = {a: per_take(a) for a in arms}
    a0 = data.get("A0") or per_take("A0")
    lo = min(r["hits"] for r in a0.values() if "hits" in r) if a0 else None
    lines = ["| arm | n | note hits (min-max) | kappa | recall | skipped s1-s4 | ring dB | in-note c / vib share | "
             "Awata dist | acc sim | melody gate (seeds passing) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, d in data.items():
        rows = [d[s] for s in sorted(d)]
        if not rows:
            continue
        gate = []
        for s, r in d.items():
            ref = a0.get(s, {})
            ok = ("hits" in r and lo is not None and r["hits"] >= lo
                  and "recall" in r and "recall" in ref and r["recall"] >= ref["recall"] - 0.07)
            gate.append(ok)
        hits = [r["hits"] for r in rows if "hits" in r]
        lines.append(
            f"| {arm} | {len(rows)} | {med(rows, 'hits')} ({min(hits):.3f}-{max(hits):.3f}) | " if hits else f"| {arm} | {len(rows)} | - | ")
        lines[-1] += (f"{med(rows, 'kappa')} | {med(rows, 'recall')} | "
                      f"{','.join(str(r.get('skipped', '-')) for r in rows)} | {med(rows, 'ring', '{:.1f}')} | "
                      f"{med(rows, 'motion', '{:.1f}')} / {med(rows, 'vib', '{:.2f}')} | {med(rows, 'awata_dist', '{:.1f}')} | "
                      f"{med(rows, 'acc_sim')} | {sum(gate)}/{len(gate)} |")
    txt = "\n".join(lines) + "\n\nMelody gate per seed vs A0: note hits >= A0's lowest seed " \
          f"({lo}) and recall >= A0 same seed - 0.07.\n"
    (R / "arms_table.md").write_text(txt)
    (R / "arms_table.json").write_text(json.dumps(data, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
