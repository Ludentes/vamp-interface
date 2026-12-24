"""Token cuts after another word, with and without the stress mark; GigaAM vocab size."""
import sys,os
C="/home/newub/w/ComfyUI"; os.chdir(C); sys.path.insert(0,C)
from transformers import Qwen2Tokenizer
t=Qwen2Tokenizer.from_pretrained(C+"/comfy/text_encoders/qwen25_tokenizer")
for w in ("флэ́шки","флэшки","фле́шки","флешки","бро́сьте","бросьте","пу́льты","пульты","но́ты","замо́к","замок"):
    ids=t(" "+w)["input_ids"]; print(w,[(i,t.decode([i])) for i in ids])
import torch,glob
for p in glob.glob(os.path.expanduser("~/.cache/gigaam/*v4_ctc*")):
    if p.endswith((".ckpt",".pt")):
        k=torch.load(p,map_location="cpu",weights_only=False,mmap=True); c=k.get("cfg",{}); print(p,str(c)[-2500:])
