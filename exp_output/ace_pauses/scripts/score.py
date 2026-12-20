"""Score ACE-Step renders for pauses + intelligibility. Writes one JSON per song to exp_output/ace_pauses/results/score/.

Per song:
- mix gaps: librosa.effects.split(top_db=35) on the mono mix (same call the parent used on the reference);
  internal gaps = spaces between non-silent intervals. Reports longest internal gap, total of internal gaps
  longer than 1.5 s, intro (first sound) and tail (after last sound).
- vocal gaps: from Whisper word timestamps (no local source separator is installed; Whisper words are the cheap
  vocal-activity proxy). Longest gap between consecutive recognised words, total of such gaps > 4 s, first-word
  time (vocal intro) and time after the last word (vocal tail). A dropped (hallucinated) window can fake a gap;
  the count of dropped windows is reported.
- Whisper word recall/CER/WER vs the lyric text, same windowed method as
  exp_output/music_symbolic/probes/intelligibility_baseline.py (faster-whisper large-v3-turbo, CPU int8, beam 5,
  temperature 0, 8 s windows with 2 s overlap, hallucinated windows dropped). normalise/cer/wer/hallucinated are
  copied from scripts/music_symbolic/qc.py (not imported: that module is being edited by another agent).
- AAS node fields (dit_score, line_coverage_mean, min line coverage) from the node's JSON if given.

Run: exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/score.py <audio> <lyrics.txt> <lang> [aas.json] [--out f.json]
     or --batch <manifest.jsonl> (one {"audio","lyrics","lang","aas","out"} per line; loads Whisper once).
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import librosa
import numpy as np

SR = 16000
HALLUCINATION_MARKERS = ("субтитр", "продолжение следует", "dimatorzok", "редактор субтитров", "thanks for watching",
                         "subtitles by", "продолжение", "thank you")
# "thank you" added after the first run: on instrumental-only windows large-v3-turbo emits "Thank you." (EN reference,
# 9 windows), which would otherwise hide every instrumental gap and inflate hyp_words.


def normalise(text, lang):
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    t = t.replace("'", "").replace("’", "")
    t = re.sub(r"[^\w\s-]", " ", t).replace("-", " ")
    return t.split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def wer(ref, hyp):
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer(ref, hyp):
    r, h = list(" ".join(ref)), list(" ".join(hyp))
    return edit_distance(r, h) / max(len(r), 1)


def hallucinated(words):
    text = " ".join(words).lower()
    if any(m in text for m in HALLUCINATION_MARKERS):
        return True
    if len(words) >= 8 and max(words.count(w) for w in set(words)) / len(words) > 0.4:
        return True
    return False


def recall(ref, hyp):
    h = list(hyp)
    n = 0
    for w in ref:
        if w in h:
            h.remove(w)
            n += 1
    return n / max(len(ref), 1)


def ref_text(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "[", "lang:")):
            continue
        out.append(s.replace("+", ""))
    return " ".join(out)


def mix_gaps(y, sr, top_db=35, min_gap=1.5):
    iv = librosa.effects.split(y, top_db=top_db)
    dur = len(y) / sr
    if len(iv) == 0:
        return {"duration_s": round(dur, 2), "mix_longest_gap_s": dur, "mix_gap_total_s": dur, "mix_intro_s": dur,
                "mix_tail_s": 0.0, "mix_gaps": []}
    gaps = [((iv[i][1]) / sr, iv[i + 1][0] / sr) for i in range(len(iv) - 1)]
    gaps = [(round(a, 2), round(b, 2)) for a, b in gaps if b - a > 0.3]
    lens = [b - a for a, b in gaps]
    return {"duration_s": round(dur, 2), "mix_longest_gap_s": round(max(lens, default=0.0), 2),
            "mix_gap_total_s": round(sum(l for l in lens if l > min_gap), 2),
            "mix_intro_s": round(iv[0][0] / sr, 2), "mix_tail_s": round(dur - iv[-1][1] / sr, 2),
            "mix_gaps": [g for g in gaps if g[1] - g[0] > min_gap]}


def whisper_pass(model, y16, lang):
    words, hyp, dropped, dropped_at = [], [], 0, []
    step, win = SR * 6, SR * 8
    for start in range(0, max(1, len(y16) - SR * 2), step):
        segs, _ = model.transcribe(y16[start:start + win], language=lang, beam_size=5, word_timestamps=True,
                                   condition_on_previous_text=False, temperature=0.0)
        segs = list(segs)
        ws = [(w.word, w.start + start / SR, w.end + start / SR) for s in segs for w in (s.words or [])]
        norm = normalise(" ".join(s.text for s in segs), lang)
        if hallucinated(norm):
            dropped += 1
            dropped_at.append(round(start / SR, 1))
            continue
        hyp += norm
        # timestamps: keep words of this window that start in its non-overlapped part (first 6 s, or all for last)
        last = start + step >= max(1, len(y16) - SR * 2)
        words += [(w, round(a, 2), round(b, 2)) for w, a, b in ws if last or a < (start + step) / SR]
    return words, hyp, dropped, dropped_at


def vocal_gaps(words, dur, min_gap=4.0):
    if not words:
        return {"voc_first_s": None, "voc_tail_s": None, "voc_longest_gap_s": dur, "voc_gap_total_s": dur,
                "voc_gaps": []}
    words = sorted(words, key=lambda w: w[1])
    gaps = [(words[i][2], words[i + 1][1]) for i in range(len(words) - 1)]
    gaps = [(round(a, 2), round(b, 2)) for a, b in gaps if b - a > min_gap]
    lens = [b - a for a, b in gaps]
    return {"voc_first_s": words[0][1], "voc_tail_s": round(dur - words[-1][2], 2),
            "voc_longest_gap_s": round(max(lens, default=0.0), 2), "voc_gap_total_s": round(sum(lens), 2),
            "voc_gaps": gaps}


def score_one(model, audio, lyrics, lang, aas=None):
    y, sr = librosa.load(str(audio), sr=None, mono=True)
    r = {"audio": str(audio), "lang": lang}
    r.update(mix_gaps(y, sr))
    y16 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
    words, hyp, dropped, dropped_at = whisper_pass(model, y16, lang)
    r.update(vocal_gaps(words, r["duration_s"]))
    ref = normalise(ref_text(lyrics), lang)
    r.update({"recall": round(recall(ref, hyp), 3), "cer": round(cer(ref, hyp), 3), "wer": round(wer(ref, hyp), 3),
              "ref_words": len(ref), "hyp_words": len(hyp), "windows_dropped": dropped, "dropped_at_s": dropped_at,
              "hyp": " ".join(hyp), "words": words})
    if aas and Path(aas).exists():
        d = json.loads(Path(aas).read_text())
        covs = [l["coverage"] for l in d["lines"] if not l["is_tag"]]
        r.update({"dit_score": d["dit_score"], "lm_score": d["lm_score"],
                  "line_coverage_mean": round(d["line_coverage_mean"], 3),
                  "line_coverage_min": round(min(c for c in covs if c is not None), 3),
                  "lines_low_cov": sum(1 for c in covs if c is not None and c < 0.5)})
    return r


def main():
    from faster_whisper import WhisperModel
    import os
    dev = os.environ.get("WHISPER_DEVICE", "cpu")  # cuda: float16; needs cublas12/cudnn9 on LD_LIBRARY_PATH (uvrun.sh)
    model = WhisperModel("large-v3-turbo", device=dev, compute_type="float16" if dev == "cuda" else "int8",
                         cpu_threads=8)
    args = sys.argv[1:]
    if args[0] == "--batch":
        jobs = [json.loads(l) for l in Path(args[1]).read_text().splitlines() if l.strip()]
    else:
        out = args[args.index("--out") + 1] if "--out" in args else None
        pos = [a for i, a in enumerate(args) if a != "--out" and (i == 0 or args[i - 1] != "--out")]
        jobs = [{"audio": pos[0], "lyrics": pos[1], "lang": pos[2], "aas": pos[3] if len(pos) > 3 else None,
                 "out": out}]
    for j in jobs:
        if j.get("out") and Path(j["out"]).exists():
            continue
        r = score_one(model, j["audio"], j["lyrics"], j["lang"], j.get("aas"))
        print(Path(j["audio"]).name, "recall", r["recall"], "mix_gap", r["mix_longest_gap_s"], r["mix_gap_total_s"],
              "voc_gap", r["voc_longest_gap_s"], r["voc_gap_total_s"], "intro", r["voc_first_s"], "tail", r["voc_tail_s"],
              "dit", r.get("dit_score"), flush=True)
        if j.get("out"):
            Path(j["out"]).parent.mkdir(parents=True, exist_ok=True)
            Path(j["out"]).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            print(json.dumps({k: v for k, v in r.items() if k != "words"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
