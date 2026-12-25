"""Prints a song.json version bar by bar: chords, sung syllables with pitch, place in the bar, stress. Args: song variant [first last]."""
import json, sys
N="C C# D D# E F F# G G# A A# B".split()
s=json.load(open(f"playground/public/songs/{sys.argv[1]}/song.json"))
print([v["id"] for v in s["variants"]], s["bpm"], s["bars"])
v=next(v for v in s["variants"] if v["id"]==sys.argv[2])
f,l=(int(x) for x in sys.argv[3:5]) if len(sys.argv)>3 else (1,s["bars"])
b=lambda e:int((e["onset_q"]+.05)//4)+1
for i in range(f,l+1):
    print(i,"|"," ".join(f"{c['symbol']}@{c['onset_q']%4:g}[{c['plain']['en']}]" for c in v["chords"] if b(c)==i),"|",
      " ".join(f"{n['syllable']}{'*' if n['stressed'] else ''}:{N[n['pitch']%12]}{n['pitch']//12-1}@{n['onset_q']-(i-1)*4:.2f}+{n.get('duration_q',n.get('dur_q',0)):.2f}" for n in v["melody"] if b(n)==i))
