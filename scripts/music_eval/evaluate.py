"""Evaluate rendered songs.

    bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate AUDIO [--score MIDI|ABC|MUSICXML]
        [--lyrics FILE] [--lang ru|en] --out JSON [--summary MD] [--no-aesthetics] [--asr whisper,gigaam]
    bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch LIST.csv --out-dir DIR
        # LIST.csv columns: label,audio,lang,lyrics,score (lyrics/score may be empty); writes DIR/<label>.json,
        # DIR/<label>.md and DIR/results.csv

Dimensions and metric definitions: module docstrings (asr, completeness, pitch, spectral, aesthetics) and
exp_output/music_eval/report.md. Gates: scripts/music_eval/gates.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import completeness as comp
from . import gates as G
from . import pitch as P
from . import spectral as SP
from .audio import SR, asr_chunks, load, separate, sha256, vocal_segments
from .sounds import compare as by_sound
from .textnorm import cer, lyric_lines, marked_lines, normalise, recall

VERSION = "1.5"   # 1.1 start/energy arc; 1.2 time-resolved reverb; 1.3 code-review fixes (melody, gates, reuse);
#                  1.4 LPC click detector, internal dead air + trailing silence;
#                  1.5 no random noise in the pitch, notes_right, words by sound (2026-12-24-measure-repair.md)


def default_asr(lang: str) -> list[str]:
    return ["gigaam", "whisper"] if lang == "ru" else ["whisper"]


def score_notes(path: str | None):
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() in (".mid", ".midi"):
        return P.read_midi_notes(str(p))
    import tempfile

    import music21
    s = music21.converter.parse(str(p))
    with tempfile.NamedTemporaryFile(suffix=".mid") as f:
        s.write("midi", fp=f.name)
        return P.read_midi_notes(f.name)


def intelligibility(vocal16, chunks, lang, lines, backends, marked=None) -> tuple[dict, dict]:
    from . import asr as A
    ref = [w for ln in lines for w in normalise(ln, lang)]
    line_words = [normalise(ln, lang) for ln in lines]
    out, compl = {}, {}
    for b in backends:
        tr = A.transcribe(vocal16, chunks, lang, b, set(ref))
        hyp = tr["words"]
        c = comp.analyse(line_words, hyp, tr["times"])
        out[b] = {"word_recall": round(recall(ref, hyp), 3), "cer": round(cer(ref, hyp), 3),
                  "ref_words": len(ref), "hyp_words": len(hyp), "clips_dropped": tr["clips_dropped"],
                  "clips_total": tr["clips_total"], "device": tr["device"], "hyp": " ".join(hyp), **by_sound(marked or lines, hyp, lang)}
        compl[b] = c
    primary = backends[0]
    return ({"primary": primary, "word_recall": out[primary]["word_recall"], "cer": out[primary]["cer"],
             **{k: out[primary][k] for k in ("word_recall_sound", "lost_words", "same_sound_words")}, "asr": out},
            {"primary": primary, **{k: compl[primary][k] for k in ("skipped_lines", "garbled_lines", "repeated_lines",
                                                                    "line_coverage_mean", "n_lines")},
             "by_asr": compl})


def inputs_key(audio, lang, lyrics, score, asr) -> dict:
    """Everything a stored result depends on besides the code version (review finding 3)."""
    h = lambda p: sha256(p) if p and Path(p).exists() else None
    return {"audio": sha256(audio), "lang": lang or None, "lyrics": h(lyrics), "score": h(score),
            "asr": list(asr) if asr else (default_asr(lang) if lang else None)}


def aesthetics_dim(audio: str) -> dict:
    from . import aesthetics as AE
    out = {"songeval": AE.songeval([audio])[audio], "audiobox": AE.audiobox([audio])[audio]}
    aas = AE.aas_lookup(audio)
    if aas:
        out["aas"] = aas
    return out


def evaluate(audio: str, lang: str | None = None, lyrics: str | None = None, score: str | None = None,
             asr: list[str] | None = None, aesthetics: bool = True) -> dict:
    import librosa
    t0 = time.time()
    res: dict = {"file": str(audio), "sha256": sha256(audio), "lang": lang, "lyrics": lyrics, "score": score,
                 "version": VERSION, "inputs": inputs_key(audio, lang, lyrics, score, asr), "dims": {}}
    mix = load(audio, SR)
    vocal, _acc = separate(audio)
    segs = vocal_segments(vocal, SR)
    d = res["dims"]
    d["structure"] = SP.structure(segs, mix, SR)
    d["start"] = SP.start(mix, vocal, segs, SR)
    f0, _per = P.f0_track(vocal, SR)
    f0v = P.mask_to_segments(f0, segs)
    d["register"] = P.register(f0v)
    d["room"] = SP.room(vocal, segs, SR)
    d["timbre"] = SP.timbre(vocal, f0v, SR)
    d["artifacts"] = SP.artifacts(audio)
    if lyrics and lang:
        lines = lyric_lines(lyrics)
        v16 = librosa.resample(vocal, orig_sr=SR, target_sr=16000)
        chunks = asr_chunks(segs, len(vocal) / SR)
        d["intelligibility"], d["completeness"] = intelligibility(v16, chunks, lang, lines, asr or default_asr(lang), marked_lines(lyrics))
    notes = score_notes(score)
    if notes:
        d["melody"] = P.melody(f0v, notes)
    if aesthetics:
        d["aesthetics"] = aesthetics_dim(audio)
    res["vocal_segments"] = segs
    res["gates"] = G.check(res)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def flatten(res: dict) -> dict:
    row = {"file": res["file"], "lang": res["lang"]}
    for dim, v in res["dims"].items():
        for k, x in v.items():
            if isinstance(x, (int, float, str)) or x is None:
                row[f"{dim}.{k}"] = x
            elif isinstance(x, dict) and dim == "aesthetics":
                for kk, xx in x.items():
                    if isinstance(xx, (int, float)):
                        row[f"{dim}.{k}.{kk}"] = xx
            elif isinstance(x, dict) and dim == "intelligibility" and k == "asr":
                for b, bv in x.items():
                    row[f"{dim}.{b}.word_recall"] = bv["word_recall"]
    for k, v in res["gates"]["checks"].items():
        row[f"gate.{k}"] = v["pass"]
    row["gate.failed"] = ";".join(res["gates"]["failed"])
    return row


def summary_md(res: dict, label: str = "") -> str:
    d = res["dims"]
    L = [f"# {label or Path(res['file']).name}", "", f"`{res['file']}` (lang {res['lang']}, harness {res['version']})", "",
         "| Dimension | Metric | Value | Gate | Tier |", "|---|---|---|---|---|"]
    for name, g in res["gates"]["checks"].items():
        L.append(f"| {g['dimension']} | {g['metric']} | {g['value']} | {'pass' if g['pass'] else '**FAIL**'} "
                 f"({g['rule']}) | {g.get('tier', '')} |")
    L += ["", "**Failed:** " + (", ".join(res["gates"]["failed"]) or "none"),
          "(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, "
          "not sound quality)", ""]
    q = d.get("intelligibility") or {}
    if q.get("lost_words"):
        L.append("Words not found: " + ", ".join(q["lost_words"]) + ". Of these, only written differently (check by ear): "
                 + (", ".join(q["same_sound_words"]) or "none"))
    if "completeness" in d:
        bad = [r for r in d["completeness"]["by_asr"][d["completeness"]["primary"]]["lines"] if r["status"] != "ok"]
        if bad:
            L.append("Lines not found or garbled: " + "; ".join(f"{r['line'] + 1}: {r['text']} ({r['status']}, "
                                                                f"{r['coverage']})" for r in bad))
        reps = d["completeness"]["by_asr"][d["completeness"]["primary"]]["repeats"]
        if reps:
            L.append("Repeated lines: " + ", ".join(f"{r['line'] + 1} at {r['time']} s" for r in reps))
    if d["artifacts"]["click_times"]:
        L.append("Clicks at: " + ", ".join(f"{t:.2f}" for t in d["artifacts"]["click_times"]) + " s")
    s = d["structure"]
    L.append(f"Intro {s.get('intro_s')} s, outro {s.get('outro_s')} s, longest vocal gap {s.get('longest_vocal_gap_s')} s.")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--score")
    ap.add_argument("--lyrics")
    ap.add_argument("--lang", choices=["ru", "en"])
    ap.add_argument("--asr", help="comma list, first is primary (default: en whisper; ru gigaam,whisper)")
    ap.add_argument("--out")
    ap.add_argument("--summary")
    ap.add_argument("--no-aesthetics", action="store_true")
    ap.add_argument("--batch")
    ap.add_argument("--out-dir")
    ap.add_argument("--refresh", action="store_true",
                    help="batch: keep existing per-song JSON, recompute only aesthetics and gates")
    a = ap.parse_args(argv)
    asr = a.asr.split(",") if a.asr else None
    if a.batch:
        out = Path(a.out_dir or "music_eval_out")
        out.mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(open(a.batch, encoding="utf-8")))
        if not a.no_aesthetics:   # one model load for the whole batch
            from . import aesthetics as AE
            AE.songeval([r["audio"] for r in rows]); AE.audiobox([r["audio"] for r in rows])
        flat = []
        for r in rows:
            dst = out / f"{r['label']}.json"
            old = json.loads(dst.read_text()) if dst.exists() else None
            key = inputs_key(r["audio"], r.get("lang") or None, r.get("lyrics") or None, r.get("score") or None, asr)
            same = bool(old) and old.get("version") == VERSION and old.get("inputs") == key
            if same and a.refresh:
                res = old
                if not a.no_aesthetics:
                    res["dims"]["aesthetics"] = aesthetics_dim(r["audio"])
                res["gates"] = G.check(res)
                dst.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))
                (out / f"{r['label']}.md").write_text(summary_md(res, r["label"]))
            elif same:
                res = old
            else:
                try:
                    res = evaluate(r["audio"], r.get("lang") or None, r.get("lyrics") or None, r.get("score") or None,
                                   asr, not a.no_aesthetics)
                except Exception as e:  # noqa: BLE001  one bad file must not lose the batch (review finding 18)
                    import traceback
                    print(r["label"], "ERROR", repr(e), flush=True)
                    (out / f"{r['label']}.error.txt").write_text(traceback.format_exc())
                    flat.append({"label": r["label"], "file": r["audio"], "lang": r.get("lang"), "gate.failed": "ERROR"})
                    continue
                res["label"] = r["label"]
                dst.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))
                (out / f"{r['label']}.md").write_text(summary_md(res, r["label"]))
            fr = flatten(res)
            fr = {"label": r["label"], **fr}
            flat.append(fr)
            print(r["label"], "failed:", res["gates"]["failed"], f"{res.get('seconds')} s", flush=True)
        keys = sorted({k for f in flat for k in f}, key=lambda k: (k not in ("label", "file", "lang"), k))
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(flat)
        return 0
    if not a.audio or not a.out:
        ap.error("AUDIO and --out are required without --batch")
    res = evaluate(a.audio, a.lang, a.lyrics, a.score, asr, not a.no_aesthetics)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))
    if a.summary:
        Path(a.summary).write_text(summary_md(res))
    print(json.dumps({"failed": res["gates"]["failed"]}), file=sys.stderr)
    return 0


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    raise SystemExit(main())
