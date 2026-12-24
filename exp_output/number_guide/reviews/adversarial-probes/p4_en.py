"""What does an ENGLISH recogniser hear with the seven heads off? Vocal stems, CPU."""
import json,sys,numpy as np,tempfile,subprocess
from faster_whisper import WhisperModel
R='/home/newub/w/vamp-interface/exp_output/';m=WhisperModel('small',device='cpu',compute_type='int8',local_files_only=True)
for s in range(1,9):
    d=json.load(open(R+f'number_guide/heads_off/results/harness/read7_s{s}.json'));f=d['file']
    for lang in ('en',None):
        seg,i=m.transcribe(f,language=lang,beam_size=5,condition_on_previous_text=False);print(s,lang,i.language,round(i.language_probability,2),'|',' '.join(x.text.strip() for x in seg)[:500],flush=True)
