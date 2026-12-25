"""Band notes per bar, version against version, from the build's piano.mid (what is played). Any note differing in pitch, time>5ms or velocity."""
import mido,sys,json
N='C C# D D# E F F# G G# A A# B'.split()
nm=lambda p:N[p%12]+str(p//12-1)
def notes(p):
    m=mido.MidiFile(p);out=[]
    for ti,t in enumerate(m.tracks):
        q=0;on={}
        for e in t:
            q+=e.time/m.ticks_per_beat
            if e.type=='note_on' and e.velocity:on[(e.channel,e.note)]=(q,e.velocity)
            elif e.type in('note_off','note_on') and (e.channel,e.note) in on:
                s,v=on.pop((e.channel,e.note));out.append((s,e.note,q-s,v,e.channel,ti))
    return sorted(out)
def bars(x,n):return [[k for k in x if b*4-.02<=k[0]<b*4+3.98] for b in range(n)]
if __name__=='__main__':
    song,a,b=sys.argv[1:4]
    P=f'playground/pipeline/work/{song}/builds/%s/midi/piano.mid'
    x,y=notes(P%a),notes(P%b);print(song,a,b,len(x),len(y))
    show=[int(i) for i in sys.argv[4:]]
    X,Y=bars(x,36),bars(y,36);dp=[];dt=[];dv=[]
    for i,(p,r) in enumerate(zip(X,Y),1):
        if [(k[1],k[4]) for k in sorted(p,key=lambda k:(round(k[0],1),k[1]))]!=[(k[1],k[4]) for k in sorted(r,key=lambda k:(round(k[0],1),k[1]))]:dp.append(i)
        if [round(k[0],2) for k in p]!=[round(k[0],2) for k in r]:dt.append(i)
        if [k[3] for k in p]!=[k[3] for k in r]:dv.append(i)
    print(' pitches differ in bars',dp);print(' times',dt);print(' vel',dv)
    for i in show:
        for z,name in((X,a),(Y,b)):print(f'  b{i} {name}:',' '.join(f"{nm(k[1])}@{k[0]-(i-1)*4:.2f}/{k[2]:.2f}v{k[3]}c{k[4]}" for k in z[i-1]))
