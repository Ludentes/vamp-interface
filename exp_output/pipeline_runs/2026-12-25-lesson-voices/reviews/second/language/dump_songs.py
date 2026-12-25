"""Print per bar the sung syllables (+pitch, onset beat) and chord labels of a published song variant. usage: dump_songs.py song variant"""
import json,sys
s=json.load(open(f'/home/newub/w/vamp-interface/playground/public/songs/{sys.argv[1]}/song.json'))
print([ (i,v['id']) for i,v in enumerate(s['variants'])], s.get('sections'), s.get('bpm'))
v=[x for x in s['variants'] if x['id']==sys.argv[2]][0]
bars={}
for n in v['melody']: bars.setdefault(int((n['onset_q']+.5)//4)+1,[[],[]])[0].append(f"{n.get('syllable',n.get('text','?'))}:{n['pitch']}@{n['onset_q']%4:.1f}/{n.get('dur_q',n.get('duration_q',0)):.1f}")
k='onset_q'
for c in v['chords']:
    q=c.get('onset_q',c.get('start_q',0)); bars.setdefault(int((q+.02)//4)+1,[[],[]])[1].append(c['symbol']+'='+str(c['plain']))
for b in sorted(bars): print(b,' '.join(bars[b][0]),'|',' ; '.join(bars[b][1]))
