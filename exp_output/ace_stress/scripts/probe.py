"""Stress probe for sung audio: which syllable of each word is the prominent one?

Pipeline (one take):
  1. vocal = Mel-Band RoFormer separation (scripts/music_eval/audio.separate, cache under audio/cache/);
     --dry skips it for an already-dry vocal stem.
  2. forced alignment of the *known* text with torchaudio MMS_FA (wav2vec2 CTC, 1130 languages, romanised
     characters, 20 ms frames), with a star token between lines to absorb extra singing (repeats, ad-libs).
  3. syllable nucleus = first vowel letter of each syllable (from the '-' split of our lyric format); its aligned
     start is the syllable onset.
  4. per syllable: dur = onset-to-next-nucleus (inter-onset interval, i.e. the sung note length), capped where the
     voice stops (> 80 ms unvoiced); loud = mean dB over the first min(dur, 250 ms); f0 = median torchcrepe pitch
     (semitones) over the first 70 % of the syllable.
  5. prominent syllable = argmax of z(dur) + 0.5 z(loud) + 0.5 z(f0) within the word ("combo"); dur-only argmax is
     also reported. The expected one is the '+' syllable.
Measured words: every polysyllabic word with a '+' mark. Words whose aligned characters have mean CTC prob < 0.2
are flagged low_conf (likely not sung / garbled) and left out of the rates.

Usage (eval env): bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/probe.py \
     --lyrics exp_output/ace_stress/lyrics/stress_test.ru.txt --out X.json AUDIO [--dry]
As a module: probe_file(audio, lyrics_path, dry=False) -> dict
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
os.environ.setdefault("MUSIC_EVAL_CACHE", str(HERE.parent / "audio/cache"))
sys.path.insert(0, str(REPO))

RU_ROMAN = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "o", "ж": "zh", "з": "z", "и": "i",
            "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
            "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
            "э": "e", "ю": "u", "я": "a"}
RU_V = set("аеёиоуыэюя")
EN_V = set("aeiouy")
CONF_MIN = 0.2


def parse_lyrics(path: str | Path) -> tuple[str, list[list[dict]]]:
    """-> (lang, lines); each word: {text, sylls (plain), stress (idx or None), roman, nuclei (roman char idx)}."""
    lang, lines = "ru", []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if raw.startswith("lang:"):
            lang = raw.split(":", 1)[1].strip()
            continue
        if not raw.strip() or raw.startswith(("#", "[")):
            continue
        words = []
        for tok in raw.split():
            core = re.sub(r"[^\w+\-']", "", unicodedata.normalize("NFC", tok)).lower()
            core = core.strip("-")
            if not core.replace("+", "").replace("-", ""):
                continue
            sylls_m = core.split("-")
            stress = next((i for i, s in enumerate(sylls_m) if "+" in s), None)
            sylls = [s.replace("+", "") for s in sylls_m]
            roman, nuclei = "", []
            vowels = RU_V if lang == "ru" else EN_V
            for s in sylls:
                nuc = None
                for ch in s:
                    r = RU_ROMAN.get(ch, ch) if lang == "ru" else (ch if ch.isalpha() or ch == "'" else "")
                    if nuc is None and ch in vowels and r:
                        nuc = len(roman)
                    roman += r
                nuclei.append(nuc)
            native, nnuc = "", []
            for syl in sylls:
                letters = [c for c in syl if c.isalpha()]
                k = next((i for i, c in enumerate(letters) if c in vowels), None)
                nnuc.append(len(native) + k if k is not None else None)
                native += "".join(letters)
            words.append({"text": "".join(sylls), "sylls": sylls, "stress": stress, "roman": roman,
                          "nuclei": nuclei, "native": native, "native_nuclei": nnuc})
        lines.append(words)
    return lang, lines


_FA = {}


def _fa():
    if not _FA:
        import torch
        from torchaudio.pipelines import MMS_FA
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _FA.update(model=MMS_FA.get_model(with_star=True).to(dev).eval(), tok=MMS_FA.get_tokenizer(),
                   align=MMS_FA.get_aligner(), dev=dev)
    return _FA


def align(v16: np.ndarray, lines: list[list[dict]]) -> tuple[list[list[list]], float]:
    """Char spans [(start_s, end_s, prob)] for each word's roman chars; frame seconds."""
    import torch
    fa = _fa()
    transcript, index = [], []
    for li, words in enumerate(lines):
        transcript.append("*")
        for wi, w in enumerate(words):
            transcript.append(w["roman"])
            index.append((li, wi))
    transcript.append("*")
    with torch.inference_mode():
        wav = torch.from_numpy(v16).float().unsqueeze(0).to(fa["dev"])
        em, _ = fa["model"](wav)
        em = torch.log_softmax(em, dim=-1) if em.max() > 0 else em
        spans = fa["align"](em[0], fa["tok"](transcript))
    fsec = len(v16) / em.shape[1] / 16000
    out = [[None] * len(ws) for ws in lines]
    k = 0
    for t, sp in zip(transcript, spans):
        if t == "*":
            continue
        li, wi = index[k]
        out[li][wi] = [(s.start * fsec, s.end * fsec, float(s.score)) for s in sp]
        k += 1
    return out, fsec


def pitch_track(v16: np.ndarray):
    import torch
    import torchcrepe
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(v16).float().unsqueeze(0)
    f0, per = torchcrepe.predict(x, 16000, hop_length=160, fmin=70, fmax=1000, model="full", batch_size=1024,
                                 device=dev, return_periodicity=True)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    per = torchcrepe.filter.median(torch.from_numpy(per)[None], 3)[0].numpy()
    semis = 12 * np.log2(np.maximum(f0, 1e-3) / 440.0) + 69
    return semis, per   # 10 ms frames


def frame_db(v16: np.ndarray) -> np.ndarray:
    import librosa
    rms = librosa.feature.rms(y=v16, frame_length=640, hop_length=160, center=True)[0]
    return 20 * np.log10(rms + 1e-9)


def _z(a):
    a = np.asarray(a, float)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-9 else np.zeros_like(a)


def measure(v16: np.ndarray, lines, spans):
    semis, per = pitch_track(v16)
    db = frame_db(v16)
    n = min(len(semis), len(db))
    semis, per, db = semis[:n], per[:n], db[:n]
    active = (per > 0.35) & (db > np.percentile(db, 95) - 35)

    def voiced_end(t0, t1):
        """First time in [t0, t1) after which the voice is off for > 80 ms; t1 if none."""
        i0, i1 = int(t0 * 100), min(int(t1 * 100), n)
        off = 0
        for i in range(i0, i1):
            off = 0 if active[i] else off + 1
            if off >= 8:
                return (i - 7) / 100
        return t1

    # flat list of nucleus onsets to find "next nucleus" across word boundaries
    flat = []
    for li, words in enumerate(lines):
        for wi, w in enumerate(words):
            sp = spans[li][wi]
            for si, nuc in enumerate(w["nuclei"]):
                flat.append((li, wi, si, sp[nuc][0] if nuc is not None else None))
    recs = []
    for li, words in enumerate(lines):
        for wi, w in enumerate(words):
            if w["stress"] is None or len(w["sylls"]) < 2 or any(x is None for x in w["nuclei"]):
                continue
            sp = spans[li][wi]
            conf = float(np.mean([p for _, _, p in sp]))
            sylls = []
            for si, nuc in enumerate(w["nuclei"]):
                t0 = sp[nuc][0]
                k = next(j for j, f in enumerate(flat) if f[:3] == (li, wi, si))
                nxt = next((f[3] for f in flat[k + 1:] if f[3] is not None), t0 + 2.0)
                nxt = min(nxt, t0 + 3.0)
                t1 = voiced_end(t0 + 0.04, nxt)
                dur = max(t1 - t0, 0.02)
                a, b = int(t0 * 100), max(int(t0 * 100) + 1, int((t0 + min(dur, 0.25)) * 100))
                loud = float(np.mean(db[a:min(b, n)])) if a < n else -120.0
                pa, pb = int(t0 * 100), max(int(t0 * 100) + 1, int((t0 + 0.7 * dur) * 100))
                seg = semis[pa:min(pb, n)][active[pa:min(pb, n)]]
                f0 = float(np.median(seg)) if len(seg) else float("nan")
                sylls.append({"syl": w["sylls"][si], "t0": round(t0, 3), "dur": round(dur, 3),
                              "loud": round(loud, 2), "f0": round(f0, 2) if f0 == f0 else None})
            d = [s["dur"] for s in sylls]
            l = [s["loud"] for s in sylls]
            f = [s["f0"] if s["f0"] is not None else np.nanmean([x["f0"] for x in sylls if x["f0"] is not None] or [0])
                 for s in sylls]
            combo = _z(d) + 0.5 * _z(l) + 0.5 * _z(f)
            recs.append({"line": li, "word": w["text"], "stress": w["stress"], "n_syll": len(sylls), "conf": round(conf, 3),
                         "low_conf": conf < CONF_MIN, "sylls": sylls,
                         "pred_combo": int(np.argmax(combo)), "pred_dur": int(np.argmax(d)),
                         "pred_loud": int(np.argmax(l)), "pred_f0": int(np.argmax(f)),
                         "dur_ratio": round(d[w["stress"]] / max(np.max([x for i, x in enumerate(d) if i != w["stress"]]), 1e-3), 3)})
    return recs


_A2 = {}


def align2(v16: np.ndarray, lines: list[list[dict]], lang: str):
    """Second, independent CTC aligner on native characters: GigaAM v4_ctc (RU, 40 ms frames) or torchaudio
    WAV2VEC2_ASR_LARGE_LV60K_960H (EN, 20 ms). Returns per word a list of char onset times (s), or None.
    FAILED VALIDATION (2026-12-20): on the CHiAKi guides, whose timing is known and where MMS is within ~15 ms,
    GigaAM drifts linearly by up to +-9 s (time base or frame-rate assumption wrong here) and wav2vec2-EN places
    long vowels ~0.7 s late (peaky CTC spike at the vowel end). Kept for the record, disabled by default."""
    import torch
    import torchaudio.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if lang not in _A2:
        if lang == "ru":
            import gigaam
            m = gigaam.load_model("v4_ctc", device=dev)
            if hasattr(m, "heads"):           # GigaAMDualASR: CTC head "raw" (plain lowercase characters)
                head, dec = m.heads["raw"], m.decodings["raw"]
            else:
                head, dec = m.head, m.decoding
            vocab = list(dec.tokenizer.vocab)
            m._probe_head = head
            _A2[lang] = ("gigaam", m, vocab, len(vocab))
        else:
            from torchaudio.pipelines import WAV2VEC2_ASR_LARGE_LV60K_960H as B
            m = B.get_model().to(dev).eval()
            labels = list(B.get_labels())
            _A2[lang] = ("w2v", m, labels, 0)
    kind, m, vocab, blank = _A2[lang]
    with torch.inference_mode():
        wav = torch.from_numpy(v16).float().unsqueeze(0).to(dev)
        if kind == "gigaam":
            enc, ln = m.forward(wav, torch.full([1], wav.shape[-1], device=dev))
            lp = m._probe_head.float()(enc.float()).float()
        else:
            em, _ = m(wav)
            lp = torch.log_softmax(em, -1).float()
    fsec = len(v16) / lp.shape[1] / 16000
    sep = " " if kind == "gigaam" else "|"
    norm = (lambda c: c.replace("ё", "е")) if kind == "gigaam" else (lambda c: c.upper())
    ids, owner = [], []
    allw = [(li, wi, w) for li, ws in enumerate(lines) for wi, w in enumerate(ws)]
    for k, (li, wi, w) in enumerate(allw):
        for ci, c in enumerate(w["native"]):
            c2 = norm(c)
            if c2 in vocab:
                ids.append(vocab.index(c2))
                owner.append((li, wi, ci))
        if k + 1 < len(allw) and sep in vocab:
            ids.append(vocab.index(sep))
            owner.append(None)
    with torch.inference_mode():
        al, sc = F.forced_align(lp, torch.tensor([ids], device=lp.device), blank=blank)
    spans = F.merge_tokens(al[0], sc[0].exp())
    out = [[[None] * len(w["native"]) for w in ws] for ws in lines]
    for sp, o in zip(spans, owner):
        if o is not None:
            out[o[0]][o[1]][o[2]] = sp.start * fsec
    return out, fsec


def agreement(words, lines, spans, spans2, tol=0.12):
    """Mark words whose syllable onsets agree between the two aligners (after the take's median offset)."""
    diffs, per = [], {}
    for li, ws in enumerate(lines):
        for wi, w in enumerate(ws):
            if any(x is None for x in w["nuclei"]) or any(x is None for x in w["native_nuclei"]):
                continue
            d = []
            for a, b in zip(w["nuclei"], w["native_nuclei"]):
                t2 = spans2[li][wi][b]
                d.append(None if t2 is None else spans[li][wi][a][0] - t2)
            per[(li, w["text"])] = d
            diffs += [x for x in d if x is not None]
    off = float(np.median(diffs)) if diffs else 0.0
    for w in words:
        d = per.get((w["line"], w["word"]))
        w["onset_diff"] = [None if x is None else round(x - off, 3) for x in d] if d else None
        w["agree"] = bool(d) and all(x is not None and abs(x - off) <= tol for x in d)
    return off


def probe_file(audio: str | Path, lyrics: str | Path, dry: bool = False) -> dict:
    import librosa
    from scripts.music_eval import audio as A
    lang, lines = parse_lyrics(lyrics)
    if dry:
        v = A.load(audio, A.SR)
    else:
        v, _ = A.separate(audio)
    v16 = librosa.resample(v, orig_sr=A.SR, target_sr=16000).astype(np.float32)
    v16 = v16 / (np.abs(v16).max() + 1e-9) * 0.9
    spans, fsec = align(v16, lines)
    words = measure(v16, lines, spans)
    off = None
    if os.environ.get("PROBE_ALIGN2"):   # experimental second aligner; NOT validated (drifts by seconds), off
        spans2, _ = align2(v16, lines, lang)
        off = agreement(words, lines, spans, spans2)
    ok = [w for w in words if not w["low_conf"]]
    return {"audio": str(audio), "lyrics": str(lyrics), "lang": lang, "dry": dry, "frame_s": fsec,
            "n_words": len(words), "n_conf": len(ok),
            "correct_combo": sum(w["pred_combo"] == w["stress"] for w in ok),
            "correct_dur": sum(w["pred_dur"] == w["stress"] for w in ok),
            "n_agree": sum(bool(w.get("agree")) for w in words), "align2_offset_s": off,
            "words": words, "spans": spans}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--lyrics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    r = probe_file(a.audio, a.lyrics, a.dry)
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(f"{a.audio}: conf {r['n_conf']}/{r['n_words']}  combo {r['correct_combo']}  dur {r['correct_dur']}")


if __name__ == "__main__":
    main()
