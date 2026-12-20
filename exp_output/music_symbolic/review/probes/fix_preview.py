# fixes-v2-defaults.md probe: fixed click gate applied to the stored qc.json click times, before the QC re-run; release-window coverage.
import json,sys
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_symbolic import qc
B='/home/newub/w/vamp-interface/exp_output/music_symbolic/'
for d in ['ru_s5','en_s5','ru_S3','en_S2','ru_s5_awata','en_s5_awata']:
    q=json.load(open(B+d+'/qc.json')); ph=json.load(open(B+d+'/openutau/vocal.phonemes.json'))
    t=q['clicks']['master']['times']; r=qc.consonant_onsets(ph,t)
    sp=qc.excused_split(t,r,q['master']['seconds'])
    allp=[p for n in ph['notes'] for p in n['phonemes']]
    span=(max(p["PositionMs"]+p["DurationMs"] for p in allp)-min(p["PositionMs"] for p in allp))/1000
    t0=min(p["PositionMs"] for p in allp)/1000; grid=[t0+k*0.01 for k in range(int(span/0.01))]
    cov=len(qc.consonant_onsets(ph,grid))/len(grid)
    print(d,'clicks',len(t),'excused',len(sp['excused']),'cap',sp['excused_cap'],'over',len(sp['releases_over_cap']),'unexpl',sp['unexplained'],'gated',len(sp['gated']),'PASS' if len(sp['gated'])<=2 else 'FAIL','cov %.3f'%cov, 'other_checks_fail',[k for k,v in q['checks'].items() if not v and k!='master_clicks'])
