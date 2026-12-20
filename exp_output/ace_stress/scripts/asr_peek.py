"""Whisper word timestamps on the separated vocal of given takes (diagnostic for the probe).
Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/asr_peek.py LANG AUDIO [--dry] ..."""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUSIC_EVAL_CACHE", str(HERE.parent / "audio/cache"))
sys.path.insert(0, str(HERE.parents[2]))
import librosa
from scripts.music_eval import audio as A, asr
lang = sys.argv[1]
dry = "--dry" in sys.argv
out = {}
for f in [a for a in sys.argv[2:] if a != "--dry"]:
    v = A.load(f) if dry else A.separate(f)[0]
    v16 = librosa.resample(v, orig_sr=A.SR, target_sr=16000)
    m = asr.whisper_model("large-v3")
    segs, _ = m.transcribe(v16, language=lang, beam_size=5, word_timestamps=True, condition_on_previous_text=False,
                           vad_filter=False, temperature=0.0)
    words = [(round(w.start, 2), round(w.end, 2), w.word) for s in segs for w in (s.words or [])]
    out[f] = words
    print("==", Path(f).name)
    print(" ".join(f"{w[2].strip()}@{w[0]}" for w in words))
(HERE.parent / "logs").mkdir(exist_ok=True)
with open(HERE.parent / "logs/asr_peek.jsonl", "a") as fh:
    for k, v in out.items():
        fh.write(json.dumps({"audio": k, "words": v}, ensure_ascii=False) + "\n")
