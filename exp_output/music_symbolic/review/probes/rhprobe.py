import sys
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_spec.spec import load_draft
from scripts.music_symbolic.score import build_song
from scripts.music_symbolic import accomp
R='/home/newub/w/vamp-interface/data/song_spec/drafts/'
for d in ['umka_v2/ru_s5','umka_v2/en_s5','umka_v2/ru_S3','umka_v2/en_S2']:
    s=build_song(load_draft(R+d+'.abc'))
    notes=accomp.accompaniment(s)
    r=accomp.check_rules(s,notes)
    v=[n.pitch for n in s.vocal if n.kind!='breath']
    print(d,s.form['key'],s.form['transpose_semitones'],'vocal',min(v),max(v),sorted(v)[len(v)//2],'rh_mel', (min(p for _,p,_ in s.rh_melody), max(p for _,p,_ in s.rh_melody)) if s.rh_melody else None, 'highest_lh',r['highest_lh'], 'lh-vs-vocal overlaps', sum(1 for n in notes if n.hand=='LH' and n.role=='bass' and any(t<n.onset+n.dur and t+dd>n.onset and p<=n.pitch for t,p,dd in [(x.onset,x.pitch,x.dur) for x in s.vocal if x.kind!='breath'])))
