"""Same-method intelligibility baseline: whole-song Whisper (faster-whisper large-v3-turbo, CPU int8, beam 5,
temperature 0, 8 s windows with 2 s overlap, hallucinated windows dropped; earlier runs: whole-file (subtitle-credit hallucinations) in intelligibility_baseline.json, VAD (drops singing) in _vad.json) word recall and CER of the symbolic finals vs the best ACE-Step seed by AAS dit_score
(exp_output/ace_aas). Each song against its own lyric text. Run with probes/uvrun.sh python -I <this>."""
import json, sys
from pathlib import Path
import librosa
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_symbolic.qc import load_model, normalise, cer, wer, hallucinated  # noqa: E402

def ref_text(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "[", "lang:")):
            continue
        out.append(s.replace("+", ""))
    return " ".join(out)

def recall(ref, hyp):
    h = list(hyp); n = 0
    for w in ref:
        if w in h:
            h.remove(w); n += 1
    return n / max(len(ref), 1)

items = []
for lang in ("ru", "en"):
    items.append((f"ace_best_umka_{lang}", ROOT / f"exp_output/ace_aas/audio/songs/umka_{lang}_s115_00001.flac",
                  ROOT / f"exp_output/ace_aas/scripts/workflows/lyrics_umka_{lang}.txt", lang))
for name, d in (("ru_s5", "ru"), ("en_s5", "en"), ("ru_S3", "ru"), ("en_S2", "en")):
    lyr = ROOT / f"data/song_spec/lyrics/umka.{d}.txt"
    items.append((f"symbolic_{name}_master", next((ROOT / "exp_output/music_symbolic/finals").glob(f"*_{name}.flac")), lyr, d))
    items.append((f"symbolic_{name}_dry_vocal", ROOT / f"exp_output/music_symbolic/{name}/final/stems/{name}_vocal_dry.flac", lyr, d))
model = load_model("large-v3-turbo")
rows = []
for name, audio, lyr, lang in items:
    y, _ = librosa.load(str(audio), sr=16000, mono=True)
    hyp, dropped = [], 0  # 8 s windows, 2 s overlap; a window with a hallucination marker or a loop is dropped
    for start in range(0, max(1, len(y) - 16000 * 2), 16000 * 6):
        segs, _ = model.transcribe(y[start:start + 16000 * 8], language=lang, beam_size=5,
                                   condition_on_previous_text=False, temperature=0.0)
        words = normalise(" ".join(s_.text for s_ in segs), lang)
        if hallucinated(words) or any(m in " ".join(words) for m in ("субтитр", "dimatorzok", "продолжение")):
            dropped += 1
            continue
        hyp += words
    ref = normalise(ref_text(lyr), lang)
    r = {"name": name, "lang": lang, "recall": round(recall(ref, hyp), 3), "cer": round(cer(ref, hyp), 3),
         "wer": round(wer(ref, hyp), 3), "ref_words": len(ref), "hyp_words": len(hyp), "windows_dropped": dropped, "hyp": " ".join(hyp)}
    rows.append(r); print(name, r["recall"], "dropped", dropped, flush=True)
out = ROOT / "exp_output/music_symbolic/probes/intelligibility_baseline_windows.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
