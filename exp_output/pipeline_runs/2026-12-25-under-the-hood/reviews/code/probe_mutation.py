# Corrupt exported numbers in a copy, then run every test of test_hood.py against the copy.
import json, shutil, tempfile, inspect
from pathlib import Path
import pytest
from playground.pipeline import export_hood as hood
from playground.pipeline.tests import test_hood as t
tmp=Path(tempfile.mkdtemp(dir="/tmp/claude-1000/s/252943243175/scratchpad")); shutil.copytree(hood.OUT,tmp,dirs_exist_ok=True)
w=json.loads((tmp/"words.data.json").read_text()); off={l*16+h for l,h in w["heads"]["off"]["B"]}
for i,l in enumerate(w["heads"]["looks"]):
    if i not in off: l["now"],l["other"],l["top"]=99.9,99.9,[[0,100.0]]
w["heads"]["stare"]["token"]=0; w["notes_with_a_pitch"]=1
for k in w["heads"]["tokens"].values(): k["text"]="WRONG"
(tmp/"words.data.json").write_text(json.dumps(w,ensure_ascii=False))
s=json.loads((tmp/"start.data.json").read_text()); s.update(notes=1,codes=1,pieces=["x"],take="nope"); (tmp/"start.data.json").write_text(json.dumps(s))
hood.OUT=tmp
pytest.main(["-q","-p","no:cacheprovider",str(Path(t.__file__))]) if False else None
n=0
for name,f in inspect.getmembers(t,inspect.isfunction):
    if not name.startswith("test_") or "drift" in name or "read_out" in name: continue
    params=inspect.signature(f).parameters
    for lang in (["en","ru"] if "lang" in params else [None]):
        for page in (t.PAGES if "name" in params else [None]):
            f(**{k:v for k,v in (("lang",lang),("name",page)) if k in params}); n+=1
print("all passed on corrupted data:",n,"cases")
