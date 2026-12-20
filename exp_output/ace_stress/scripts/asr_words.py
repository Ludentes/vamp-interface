"""Word-timed ASR on vocal-activity chunks of the separated vocal: GigaAM v4_ctc (RU) or faster-whisper large-v3
(EN, word timestamps). An independent check of the MMS forced alignment and a lyric-recall measure.
Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/asr_words.py [--lang en] AUDIO... [--dry]
       ... --log logs/gen_text.jsonl   (all takes of a generation log; skips audio already in logs/asr_words.jsonl)
Appends to logs/asr_words.jsonl."""
import json, os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUSIC_EVAL_CACHE", str(HERE.parent / "audio/cache"))
sys.path.insert(0, str(HERE.parents[2]))
import librosa, soundfile as sf, torch, gigaam
from scripts.music_eval import audio as A
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("audio", nargs="*")
ap.add_argument("--lang", default="ru")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--log", action="append", default=[])
a_ = ap.parse_args()
ARCH = HERE.parent
done = set()
if (ARCH / "logs/asr_words.jsonl").exists():
    done = {json.loads(l)["audio"] for l in (ARCH / "logs/asr_words.jsonl").read_text().splitlines() if l.strip()}
jobs = [(f, a_.lang) for f in a_.audio]
for lg in a_.log:
    for l in (ARCH / lg).read_text().splitlines():
        r = json.loads(l)
        if r.get("status") == "success":
            jobs.append((str(ARCH / "audio" / r["audio"]), r["lang"]))
m = None
wm = None
dry = a_.dry
for f, lang in jobs:
    if f in done:
        continue
    done.add(f)
    if lang == "ru" and m is None:
        m = gigaam.load_model("v4_ctc", device="cuda" if torch.cuda.is_available() else "cpu")
    if lang == "en" and wm is None:
        from scripts.music_eval import asr as ASR
        wm = ASR.whisper_model("large-v3")
    v = A.load(f) if dry else A.separate(f)[0]
    segs = A.vocal_segments(v)
    chunks = A.asr_chunks(segs, len(v) / A.SR)
    v16 = librosa.resample(v, orig_sr=A.SR, target_sr=16000)
    words = []
    for a, b in chunks:
        clip = v16[int(a * 16000):int(b * 16000)]
        if lang == "en":
            segs_, _ = wm.transcribe(clip, language="en", beam_size=5, word_timestamps=True,
                                     condition_on_previous_text=False, vad_filter=False, temperature=0.0)
            for sg in segs_:
                for w in (sg.words or []):
                    words.append((round(a + w.start, 2), w.word.strip()))
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            sf.write(t.name, clip, 16000)
            r = m.transcribe(t.name, word_timestamps=True)
        if isinstance(r, dict):
            r = r.get("raw", next(iter(r.values())))
        for w in (r.words or []):
            words.append((round(a + w.start, 2), w.text))
    print("==", Path(f).name, " ".join(f"{t}@{s}" for s, t in words), flush=True)
    with open(HERE.parent / "logs/asr_words.jsonl", "a") as fh:
        fh.write(json.dumps({"audio": f, "lang": lang, "words": words}, ensure_ascii=False) + "\n")
