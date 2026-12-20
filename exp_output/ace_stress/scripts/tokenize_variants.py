"""Show how ACE 1.5's lyric tokenizer (ComfyUI's qwen25_tokenizer, Qwen2Tokenizer) splits stress-marked text.
Run with ComfyUI's venv: ~/w/ComfyUI/.venv/bin/python tokenize_variants.py"""
import json, sys, unicodedata
from pathlib import Path
from transformers import Qwen2Tokenizer
tok = Qwen2Tokenizer.from_pretrained("/home/newub/w/ComfyUI/comfy/text_encoders/qwen25_tokenizer")
print("normalizer/NFC check:", repr(tok.decode(tok("е\u0308")["input_ids"])), tok("е\u0308")["input_ids"], tok("ё")["input_ids"])
words = ["замок", "замо\u0301к", "за\u0301мок", "замОк", "зам+ок", "замоок", "за-мок", "проснется", "проснётся",
         "Умка", "У\u0301мка", "УМка", "Umka", "zamók", "zamok", "молоко", "малако", "record", "reCORD", "re-cord", "rekord"]
rows = []
for w in words:
    ids = tok(" " + w)["input_ids"]
    pieces = [tok.decode([i]) for i in ids]
    rows.append({"text": w, "nfc_same": unicodedata.normalize("NFC", w) == w, "ids": ids, "pieces": pieces})
    print(f"{w!r:22} {len(ids):2} {pieces} {ids}")
out = Path(__file__).resolve().parents[1] / "logs/tokenize_variants.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
