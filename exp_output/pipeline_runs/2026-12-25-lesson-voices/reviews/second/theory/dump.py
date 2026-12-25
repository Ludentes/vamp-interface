"""dump one song: chords per bar, melody per version. usage dump.py song version..."""
import json,sys
N='C C# D D# E F F# G G# A A# B'.split()
d=json.load(open(f'playground/public/songs/{sys.argv[1]}/song.json'))
for v in d['variants']:
    if len(sys.argv)>2 and v['id'] not in sys.argv[2:]: continue
    print('##',v['id'])
    print(' '.join(f"[{i}]b{c['onset_q']/4+1:g}:{c['symbol']}" for i,c in enumerate(v['chords'])))
    bar=None;out=[]
    for i,n in enumerate(v['melody']):
        b=int((n['onset_q']+.3)//4)+1
        if b!=bar: out.append(f"\n b{b}| ");bar=b
        out.append(f"{i}:{n.get('syllable',n.get('text',n.get('lyric')))}{'*' if n.get('stressed') else ''}:{N[n['pitch']%12]}{n['pitch']//12-1}@{n['onset_q']%4:.2f}/{n['dur_q']:.2f} ")
    print(''.join(out))
print(d['variants'][0]['melody'][0], d['variants'][0]['chords'][0])
