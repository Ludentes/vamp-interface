"""What the band plays while the last word of the line is held (bar 10, beat 2.04 to 3.63), A/B/C: MIDI notes sounding and pitch-class energy of the band stem."""
import sys,json,numpy as np,soundfile as sf
sys.path.insert(0,sys.path[0]);from band_midi import notes,nm
W=sys.argv[1];q=60/132;N='C C# D D# E F F# G G# A A# B'.split()
for s in('umka-jazz-en','umka-jazz'):
  for vid in('original','half-close','surprise'):
    for name,a,b in(('beat 1 (before the word)',36.0,37.0),('under the word',37.04,38.63),('whole bar',36,40)):
        n=[f"{nm(k[1])}@{k[0]-36+1:.2f}" for k in notes(f'playground/pipeline/work/{s}/builds/{vid}/midi/piano.mid') if a-.01<=k[0]<b-.01]
        y,r=sf.read(f'{W}/{s}/{vid}_band.wav');x=y.mean(1)[int(a*q*r):int(b*q*r)];x=x*np.hanning(len(x))
        X=np.abs(np.fft.rfft(x,1<<18))**2;F=np.fft.rfftfreq(1<<18,1/r);pc=np.zeros(12)
        for m in range(28,72):
            f=440*2**((m-69)/12);pc[m%12]+=X[(F>f*2**(-1/36))&(F<f*2**(1/36))].sum()
        pc/=pc.sum();print(s,vid,name,'|',' '.join(n),'|',' '.join(f"{N[i]}:{100*pc[i]:.0f}%" for i in np.argsort(-pc)[:6]),f'| E {100*pc[4]:.1f}%')
