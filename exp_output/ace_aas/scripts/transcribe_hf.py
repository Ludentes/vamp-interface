"""Whisper reference transcripts with transformers (ComfyUI venv, GPU). Independent of AAS: no lyric prompt.

Used instead of transcribe.py (faster-whisper) because the faster-whisper venv's CUDA wheels were still
downloading from PyPI at ~1 MB/s. openai/whisper-large-v3 @ 06f233fe (HF cache), fp16, sequential long-form
decoding over the full 120 s (no 30 s chunk stitching), language fixed per file, beam 5,
condition_on_prev_tokens=False, segment timestamps on. Audio decoded with the ffmpeg CLI to 16 kHz mono.

Run memory-capped, while no other job holds the GPU memory it needs (~4 GB):
  systemd-run --user --scope -p MemoryMax=32G /home/newub/w/ComfyUI/.venv/bin/python \
      exp_output/ace_aas/scripts/transcribe_hf.py --audio exp_output/ace_aas/audio/songs --out exp_output/ace_aas/whisper
Output JSON matches transcribe.py's layout (segments[].words[] holds the segment's words, no word times).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

REV = "06f233fe06e710322aca913c1bc4249a0d71fce1"


def load16k(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--beams", type=int, default=5)
    a = ap.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(a.model, revision=REV)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, revision=REV, torch_dtype=torch.float16).cuda().eval()
    short = a.model.split("/")[-1].replace("whisper-", "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.audio).glob("*.flac")):
        tag = f.name.split("_000")[0]
        dst = out / f"{tag}.{short}.json"
        if dst.exists():
            continue
        lang = tag.split("_")[1]
        t0 = time.time()
        audio = load16k(f)
        feats = proc(audio, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest",
                     return_attention_mask=True)
        if feats.input_features.shape[-1] < 3000:
            feats = proc(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        inp = {k: v.cuda() for k, v in feats.items()}
        inp["input_features"] = inp["input_features"].half()
        with torch.inference_mode():
            gen = model.generate(**inp, language=lang, task="transcribe", num_beams=a.beams,
                                 condition_on_prev_tokens=False, return_timestamps=True,
                                 return_segments=True)
        segs = gen["segments"][0] if isinstance(gen, dict) else []
        seg_out = []
        for s in segs:
            text = proc.tokenizer.decode(s["tokens"], skip_special_tokens=True)
            seg_out.append({"start": float(s["start"]), "end": float(s["end"]), "text": text,
                            "words": [{"w": w} for w in text.split()]})
        if not seg_out:  # fall back to the plain sequence
            seq = gen["sequences"] if isinstance(gen, dict) else gen
            text = proc.batch_decode(seq, skip_special_tokens=True)[0]
            seg_out = [{"start": 0.0, "end": len(audio) / 16000, "text": text, "words": [{"w": w} for w in text.split()]}]
        rec = {"file": f.name, "tag": tag, "model": f"{a.model}@{REV}", "language": lang,
               "duration": len(audio) / 16000, "seconds": round(time.time() - t0, 2),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "segments": seg_out}
        dst.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(tag, rec["seconds"], " ".join(s["text"].strip() for s in seg_out)[:150], flush=True)


if __name__ == "__main__":
    main()
