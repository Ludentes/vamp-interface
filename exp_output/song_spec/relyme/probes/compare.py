"""Compare the ReLyMe port with score_spec and with Kirill's ratings of the eight winners (two packs).

Inputs (written by run_relyme.sh / score_spec, see report.md): relyme_<mode>.json, score_spec_all.json.
Run: uv run --no-project --with numpy --with scipy --with pronouncing python -I exp_output/song_spec/relyme/probes/compare.py
Writes compare.json next to the inputs and prints the tables used in report.md.
"""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scipy.stats import spearmanr  # noqa: E402

from scripts.music_spec.spec import load_draft, syllable_tokens  # noqa: E402

OUT = REPO / "exp_output/song_spec/relyme"
PACKS = {"plain": "winners-2026-12-20", "sung": "winners-sung-2026-12-20"}


def ratings(pack):
    key = json.loads((REPO / f"exp_output/song_spec/listening/_keys/{pack}.json").read_text())
    out = {}
    for r in csv.DictReader(open(REPO / f"exp_output/song_spec/listening/{pack}/ratings.csv")):
        v = r["score (1-5)"].strip().replace(",", ".")
        if v:
            out[key[r["id"]]["draft"]] = float(v)
    return out


def relyme_rows(mode):
    rows = {}
    for r in json.loads((OUT / f"relyme_{mode}.json").read_text())["results"]:
        if "error" in r:
            continue
        s = dict(r["scores"])
        s["overall"] = r["overall"]
        s["overall_no_struct"] = r["overall_no_struct"]
        s.update({f"var_{k}": v for k, v in r["variants"].items()})
        rows[r["draft"]] = (s, r)
    return rows


def ours():
    rows = {}
    for r, p in zip(json.loads((OUT / "score_spec_all.json").read_text())["results"], sorted_drafts()):
        m = dict(r["means"])
        m["mean4"] = sum(m.values()) / len(m)
        for g, d in r.get("scores", {}).items():
            m.update({f"{g}.{k}": v for k, v in d.items()})
        m["pass"] = r["pass"]
        rows[p] = m
    return rows


def sorted_drafts():
    """The draft list both scorers were run on, in argument order (drafts.txt, a snapshot)."""
    return (OUT / "drafts.txt").read_text().split()


def rho(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 4 or len({a for a, _ in pairs}) < 2:
        return None, len(pairs), None
    r, p = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
    return round(float(r), 2), len(pairs), round(float(p), 3)


def line_table(draft, rel):
    """Per lyric line: our scorer's text rules re-run per line, next to ReLyMe's violations."""
    from scripts.music_spec import relyme_score as R
    from scripts.music_spec.lyrics import norm
    spec = load_draft(REPO / draft)
    side = json.loads((REPO / draft).with_suffix(".lyrics.json").read_text())
    _, rwords = R.lyric_words((REPO / side["lyrics"]).read_text())
    last_word, text = {}, {}
    for w in rwords:
        last_word[w.line] = norm("".join(w.parts))
        text[w.line] = (text.get(w.line, "") + " " + "".join(w.parts).replace("+", "").replace("-", "")).strip()
    notes = spec.notes
    toks = syllable_tokens(spec)
    out = {}
    for li in range(len(spec.lyrics.lines)):
        ln = [n for n in notes if n.line == li]
        last = ln[-1]
        i = notes.index(last)
        beat = spec.beat_length(spec.bar_at(last.onset)[2])
        gap = (notes[i + 1].onset - last.onset - last.dur) if i + 1 < len(notes) else 1.0
        ours_end = gap >= 0.25 or last.dur >= beat - 1e-6
        bad_down = [t for (t, f, _), s in zip(toks, spec.lyrics.syllables)
                    if s.line == li and spec.metric_weight(f.onset) == 1.0 and s.poly and not s.stressed]
        words = {}
        for (t, f, run), s in zip(toks, spec.lyrics.syllables):
            if s.line == li:
                words.setdefault(s.word, []).append((s, f, run))
        miss = []
        for w in words.values():
            if len(w) < 2:
                continue
            key = [(spec.metric_weight(f.onset), sum(x.dur for x in run)) for _, f, run in w]
            si = next((k for k, (s, _, _) in enumerate(w) if s.stressed), None)
            if si is not None and not all(key[si] >= o for k, o in enumerate(key) if k != si):
                miss.append("".join(s.text for s, _, _ in w))
        v = rel["violations"].get(str(li), {})
        end_viol = [x for x in v.get("no_rest_at_mark", []) if x["word"] == last_word[li]]
        out[li] = {"text": text[li], "ours_line_end_ok": ours_end, "last_gap_q": round(gap, 3),
                   "last_dur_q": last.dur, "ours_bad_downbeat": bad_down, "ours_stress_miss": miss,
                   "relyme_line_end_rest": not end_viol,
                   "relyme": {k: [x.get("syllable") or x.get("word") for x in vv] for k, vv in v.items() if k != "text"}}
    return out


def main():
    rp = {k: ratings(v) for k, v in PACKS.items()}
    our = ours()
    report = {"packs": {k: {d: s for d, s in v.items()} for k, v in rp.items()}}
    metrics_rel = ["overall_no_struct", "overall", "contour", "sw", "aux", "key", "ps", "mr", "bp", "rhythm",
                   "structure", "pd", "dd", "md", "var_mr_rest_or_long_note", "var_aux_on_beat", "var_key_on_beat",
                   "var_key_stressed_only"]
    metrics_our = ["mean4", "text", "melody", "rhythm", "harmony", "text.stress_fit", "text.downbeat_function",
                   "text.line_ends", "melody.literal_repeat", "melody.development"]
    for mode in ("section", "comma", "period"):
        rel = relyme_rows(mode)
        sec = report.setdefault(mode, {})
        for pack, rt in rp.items():
            ds = sorted(rt)
            sec[f"ratings_{pack}"] = {m: rho([rel[d][0][m] if d in rel else None for d in ds], [rt[d] for d in ds])
                                      for m in metrics_rel}
            if mode == "section":
                report[f"ours_vs_ratings_{pack}"] = {m: rho([our[d].get(m) for d in ds], [rt[d] for d in ds])
                                                     for m in metrics_our}
        both = sorted(d for d in rel if d in our and our[d]["pass"])
        sec["relyme_vs_ours"] = {f"{a}~{b}": rho([rel[d][0][a] for d in both], [our[d][b] for d in both])
                                 for a in ("overall_no_struct", "overall", "contour", "rhythm", "sw", "ps", "mr",
                                           "structure")
                                 for b in ("mean4", "text", "melody", "rhythm", "harmony", "text.line_ends",
                                           "text.downbeat_function", "text.stress_fit")}
        sec["n_both_pass"] = len(both)
        groups = {}
        for d, (s, _) in rel.items():
            groups.setdefault(d.split("/")[-2], []).append(s["overall_no_struct"])
        sec["group_mean_overall_no_struct"] = {g: round(sum(v) / len(v), 3) for g, v in sorted(groups.items())}
        ogroups = {}
        for d in rel:
            if d in our:
                ogroups.setdefault(d.split("/")[-2], []).append(our[d]["mean4"])
        sec["group_mean_ours_mean4"] = {g: round(sum(v) / len(v), 3) for g, v in sorted(ogroups.items())}
    # per-line comparison on the eight rated drafts, section mode
    rel = relyme_rows("section")
    lines = {}
    agree = {"both_ok": 0, "both_bad": 0, "ours_ok_relyme_bad": 0, "ours_bad_relyme_ok": 0}
    for d in sorted(rp["plain"]):
        tab = line_table(d, rel[d][1])
        lines[d] = {"rating_plain": rp["plain"][d], "rating_sung": rp["sung"].get(d), "lines": tab}
        for row in tab.values():
            o, q = row["ours_line_end_ok"], row["relyme_line_end_rest"]
            agree["both_ok" if o and q else "both_bad" if not o and not q else
                  "ours_ok_relyme_bad" if o else "ours_bad_relyme_ok"] += 1
    report["line_end_agreement_rated"] = agree
    report["lines_rated"] = lines
    (OUT / "compare.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    def show(title, d):
        print(f"\n{title}")
        for k, (r, n, p) in sorted(d.items(), key=lambda kv: -abs(kv[1][0] or 0)):
            if r is not None:
                print(f"  {k:40s} rho={r:+.2f} n={n} p={p}")
    for mode in ("section", "comma", "period"):
        for pack in PACKS:
            show(f"[{mode}] ReLyMe vs ratings ({pack})", report[mode][f"ratings_{pack}"])
    for pack in PACKS:
        show(f"score_spec vs ratings ({pack})", report[f"ours_vs_ratings_{pack}"])
    show(f"[section] ReLyMe vs score_spec over drafts passing our gates (n={report['section']['n_both_pass']})",
         {k: v for k, v in report["section"]["relyme_vs_ours"].items() if v[0] is not None and abs(v[0]) >= 0.25})
    for mode in ("section", "comma", "period"):
        print(f"\n[{mode}] group means ReLyMe overall_no_struct", report[mode]["group_mean_overall_no_struct"])
    print("score_spec mean4 by group", report["section"]["group_mean_ours_mean4"])
    print("\nline-end agreement on the 8 rated drafts:", agree)


if __name__ == "__main__":
    main()
