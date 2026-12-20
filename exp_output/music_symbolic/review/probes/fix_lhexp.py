# fixes-v2-defaults.md probe: v1 rule vs the parent accomp.py and the logged v1/v2 accompaniment; check_rules on the v2 drafts. Set the parent path before running.
import sys, importlib.util, json
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_spec.spec import load_draft
from scripts.music_symbolic.score import build_song
from scripts.music_symbolic import accomp
spec=importlib.util.spec_from_file_location('accomp_old','ACCOMP_OLD (git show 33f720f^:scripts/music_symbolic/accomp.py saved to a file)')
old=importlib.util.module_from_spec(spec); sys.modules['accomp_old']=old; spec.loader.exec_module(old)
R='/home/newub/w/vamp-interface/data/song_spec/drafts/'
key=lambda ns:[(n.onset,n.pitch,n.dur,n.role) for n in ns]
for d in ['yue2/ru_s5','yue2/en_s5','staged/ru_S3','staged/en_S2']:
    s=build_song(load_draft(R+d+'.abc'),tessitura=None)
    print('v1key',d,key(old.left_hand(s))==key(accomp.left_hand(s)), 'old rules', old.check_rules(s, old.accompaniment(s))['accomp_not_below_melody'])
B='/home/newub/w/vamp-interface/exp_output/music_symbolic/'
for d in ['ru_s5','en_s5','ru_S3','en_S2']:
    sc=json.load(open(B+d+'/logs/score.json'))
    s=build_song(load_draft(R+'umka_v2/'+d+'.abc'))
    logged=[(a['onset_q'],a['pitch'],a['dur_q'],a['role']) for a in sc['accompaniment'] if a['hand']=='LH']
    print('v2key',d,sorted(logged)==sorted(key(accomp.left_hand(s))))
full=lambda ns:sorted((n.onset,n.pitch,n.dur,n.role,n.hand,n.vel) for n in ns)
for d,v in [('yue2/ru_s5','ru_s5_v1'),('yue2/en_s5','en_s5_v1'),('staged/ru_S3','ru_S3_v1'),('staged/en_S2','en_S2_v1')]:
    s=build_song(load_draft(R+d+'.abc'),tessitura=None)
    sc=json.load(open(B+v+'/logs/score.json'))
    logged=sorted((a['onset_q'],a['pitch'],a['dur_q'],a['role'],a['hand'],a['vel']) for a in sc['accompaniment'])
    print('full v1',d,full(old.accompaniment(s))==full(accomp.accompaniment(s)), 'vs logged', logged==full(accomp.accompaniment(s)))
for d in ['ru_s5','en_s5','ru_S3','en_S2']:
    s=build_song(load_draft(R+'umka_v2/'+d+'.abc'))
    print(d, {k:v for k,v in accomp.check_rules(s, accomp.accompaniment(s)).items()})
