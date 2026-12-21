"""Probe: does a take follow our tune line by line, beyond what the whole-song dtw_kappa says?

For each (label, audio, guide JSON) row: harness pieces unchanged (audio.separate (cached), vocal_segments,
pitch.f0_track, mask_to_segments, pitch.melody) give the whole-song numbers; then per lyric line (window = the line's
span on the guide timeline, from the build's score.json line_spans_q, +-1.5 s) pitch.melody is run on that window
alone (its own +-5 s offset search, transposition, DTW and shuffled-note chance, 10 shuffles). Lines are short
(5-10 notes), so per-line kappa is noisy: read the pattern and the share of lines >= 0.5, not single values.
Also writes a PNG per row: take f0 (MIDI, blue) over the score notes (grey bars, after the whole-song global offset
and transposition), 4 panels.

Usage (harness env): bash scripts/music_eval/uvrun.sh python exp_output/ace_ru_cover/probes/line_melody.py ROWS.csv OUT_DIR
ROWS.csv columns: label,audio,guide   (guide = final_v3 guide JSON; its *_score_sung.mid is the reference)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
from scripts.music_eval import pitch as P  # noqa: E402
from scripts.music_eval.audio import SR, separate, vocal_segments  # noqa: E402
from render_guides import midi_notes  # noqa: E402


def f0_of(audio):
    voc, _ = separate(audio)
    f0, _ = P.f0_track(voc, SR)
    return P.mask_to_segments(f0, vocal_segments(voc))


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for r in rows:
        g = json.loads(Path(r["guide"]).read_text())
        score = json.loads((Path(g["build"]) / "logs/score.json").read_text())
        beat = 60.0 / g["bpm"]
        notes = midi_notes(Path(g["score_midi"]).with_name(f"{g['name']}_score_sung.mid"))
        f0 = f0_of(r["audio"])
        whole = P.melody(f0, notes)
        lines = []
        for i, (q0, q1) in enumerate(score["line_spans_q"]):
            t0, t1 = q0 * beat - g["shift_s"], q1 * beat - g["shift_s"]
            ln = [n for n in notes if t0 - 0.05 <= n[0] < t1]
            if len(ln) < 2:
                continue
            w0 = max(0.0, t0 - 1.5)
            a, b = int(w0 / P.HOP_S), int((t1 + 1.5) / P.HOP_S)
            seg = f0[a:b]
            if np.sum(~np.isnan(seg)) < 30:
                lines.append({"line": i, "t0": round(t0, 2), "kappa": None, "voiced_frames": int(np.sum(~np.isnan(seg)))})
                continue
            m = P.melody(seg, [(x - w0, y - w0, p) for x, y, p in ln], shuffles=10)
            lines.append({"line": i, "t0": round(t0, 2), "kappa": m.get("dtw_kappa"),
                          "pacc_transp": m.get("pitch_acc_50c_transp"), "chroma": m.get("chroma_acc_50c"),
                          "vrecall": m.get("voicing_recall"), "transp": m.get("transpose_st"),
                          "offset_s": m.get("global_offset_s")})
        ks = [x["kappa"] for x in lines if x["kappa"] is not None]
        summary[r["label"]] = {
            "whole": {k: whole.get(k) for k in ("dtw_kappa", "pitch_acc_50c", "pitch_acc_50c_transp", "chroma_acc_50c",
                                                "voicing_recall", "onset_f1_100ms", "transpose_st", "global_offset_s")},
            "line_kappa_median": round(float(np.median(ks)), 3) if ks else None,
            "line_kappa_share_ge_0p5": round(float(np.mean(np.array(ks) >= 0.5)), 3) if ks else None,
            "lines_unvoiced": sum(1 for x in lines if x["kappa"] is None),
            "lines": lines}
        plot(f0, notes, whole, out / f"{r['label']}.png", r["label"], score, beat, g["shift_s"])
        print(r["label"], json.dumps({k: v for k, v in summary[r["label"]].items() if k != "lines"}), flush=True)
    (out / "line_melody.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


def plot(f0, notes, whole, path, title, score, beat, shift):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    off, k = whole.get("global_offset_s", 0.0), whole.get("transpose_st", 0)
    t = np.arange(len(f0)) * P.HOP_S
    vm = 69 + 12 * np.log2(f0 / 440.0)
    end = max(t[-1], notes[-1][1] + off)
    nrow = 4
    fig, axs = plt.subplots(nrow, 1, figsize=(18, 3.2 * nrow))
    for i, ax in enumerate(axs):
        lo, hi = end * i / nrow, end * (i + 1) / nrow
        for a, b, p in notes:
            if b + off < lo or a + off > hi:
                continue
            ax.plot([a + off, b + off], [p + k, p + k], color="0.6", lw=6, solid_capstyle="butt")
        for j, (q0, _) in enumerate(score["line_spans_q"]):
            x = q0 * beat - shift + off
            if lo <= x <= hi:
                ax.axvline(x, color="0.85", lw=0.8)
                ax.text(x, 75, f"L{j + 1}", fontsize=7, color="0.4")
        sel = (t >= lo) & (t <= hi)
        ax.plot(t[sel], vm[sel], ".", ms=1.5, color="tab:blue")
        ax.set_xlim(lo, hi)
        ax.set_ylim(52, 77)
        ax.set_ylabel("MIDI")
    axs[0].set_title(f"{title}: f0 (blue) vs score (grey, offset {off:+.2f} s, transp {k:+d}); "
                     f"kappa {whole.get('dtw_kappa')}, pacc {whole.get('pitch_acc_50c')}")
    axs[-1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
