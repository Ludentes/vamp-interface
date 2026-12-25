"""Level of G#3/G#4 (E7's third) and G in the blues band stem while each blue note of bars 3-5 is sung."""
import sys,json,numpy as np,soundfile as sf
W=sys.argv[1];q=60/92
for s in('umka-blues-en','umka-blues'):
    y,r=sf.read(f'{W}/{s}/original_band.wav');y=y.mean(1)
    d=json.load(open(f'playground/public/songs/{s}/song.json'))['variants'][0]
    def lev(a,b,f):
        x=y[int(a*r):int(b*r)]*np.hanning(int(b*r)-int(a*r));n=1<<17;X=np.abs(np.fft.rfft(x,n))/len(x);F=np.fft.rfftfreq(n,1/r)
        return 20*np.log10(X[(F>f*2**(-.3/12))&(F<f*2**(.3/12))].max()+1e-9)
    print(s,'reference chord b3 beat1, G#3', f"{lev(8*q+.03,9*q,207.65):.0f} dB")
    for n in d['melody'][:28]:
        if n['pitch']!=67:continue
        a,b=n['onset_q']*q,(n['onset_q']+n['dur_q'])*q
        print(f"  b{int(n['onset_q']//4)+1}@{n['onset_q']%4:.2f} {n['syllable']}: G#3 {lev(a+.03,b,207.65):.0f}  D3 {lev(a+.03,b,146.8):.0f} G3 {lev(a+.03,b,196):.0f} C#4 {lev(a+.03,b,277.2):.0f}")
