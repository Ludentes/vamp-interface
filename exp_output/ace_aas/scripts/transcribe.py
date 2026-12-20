"""Whisper reference transcripts for the generated songs (independent of AAS: no lyric prompt is given).

faster-whisper large-v3 (Systran CTranslate2 weights from the local HF cache), language fixed per file,
beam 5, word timestamps, condition_on_previous_text=False (stops one hallucination propagating), no VAD.
ctranslate2 needs the pip nvidia cuBLAS 12 / cuDNN 9 libs on LD_LIBRARY_PATH (reproduce.sh sets it).

Run with the whisper venv (outside the repo):
  /home/newub/w/.venvs/ace_aas_whisper/bin/python exp_output/ace_aas/scripts/transcribe.py \
      --audio exp_output/ace_aas/audio/songs --out exp_output/ace_aas/whisper [--model large-v3] [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute_type", default="float16")
    a = ap.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.audio).glob("*.flac")):
        tag = f.name.split("_000")[0]
        dst = out / f"{tag}.{a.model}.json"
        if dst.exists():
            continue
        lang = tag.split("_")[1]
        t0 = time.time()
        segs, info = model.transcribe(str(f), language=lang, beam_size=5, word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False)
        segs = list(segs)
        rec = {"file": f.name, "tag": tag, "model": a.model, "language": lang, "duration": info.duration,
               "seconds": round(time.time() - t0, 2),
               "segments": [{"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob,
                             "no_speech_prob": s.no_speech_prob,
                             "words": [{"w": w.word, "s": w.start, "e": w.end, "p": w.probability}
                                       for w in (s.words or [])]} for s in segs]}
        dst.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(tag, rec["seconds"], " ".join(s.text.strip() for s in segs)[:160], flush=True)


if __name__ == "__main__":
    main()
