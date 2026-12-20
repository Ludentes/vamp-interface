import sys, importlib.util
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_spec.spec import load_draft
from scripts.music_symbolic.score import build_song
from scripts.music_symbolic import accomp
spec=importlib.util.spec_from_file_location('accomp_old','/tmp/claude-1000/s/252943243175/scratchpad/old/accomp_old.py')
old=importlib.util.module_from_spec(spec); sys.modules['accomp_old']=old; spec.loader.exec_module(old)
R='/home/newub/w/vamp-interface/data/song_spec/drafts/'
for d in ['yue2/ru_s5','yue2/en_s5','staged/ru_S3','staged/en_S2']:
    s=build_song(load_draft(R+d+'.abc'),tessitura=None)
    a=[(n.onset,n.pitch,n.dur,n.role) for n in old.left_hand(s)]; b=[(n.onset,n.pitch,n.dur,n.role) for n in accomp.left_hand(s)]
    print('v1-key',d,'old',len(a),'new',len(b),'identical',a==b, 'diff', len(set(a)^set(b)))
for d in ['umka_v2/ru_s5','umka_v2/en_s5','umka_v2/ru_S3','umka_v2/en_S2']:
    s=build_song(load_draft(R+d+'.abc'))
    lh=accomp.left_hand(s)
    spans=accomp.chord_spans(s.chords,s.end_q)
    empty=0; dropped=0; total=0
    melody=[(v.onset,v.pitch,v.dur) for v in s.vocal if v.kind!='breath']+s.rh_melody
    for st,e,c in spans:
        arps=[n for n in lh if n.role=='arp' and st-1e-9<=n.onset<e-1e-9]
        n=max(1,round((e-st)/accomp.EIGHTH)); exp=n-1
        total+=exp; dropped+=exp-len(arps)
        if exp>0 and not arps: empty+=1
    print('v2',d,'transpose',s.form['transpose_semitones'] if hasattr(s,'form') else '', 'arp slots',total,'dropped',dropped,'spans with no arp',empty,'of',len(spans))
