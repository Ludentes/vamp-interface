"""Parameter counts, ops, random nodes of CHiAKi's ONNX graphs."""
import onnx, numpy as np, onnx.numpy_helper as nh
from collections import Counter
S="/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Chiaki/"
def graphs(g):
    yield g
    for n in g.node:
        for a in n.attribute:
            if a.type==onnx.AttributeProto.GRAPH: yield from graphs(a.g)
for f in ["files/linguistic-dur","files/dur","files/linguistic-pitch","files/pitch","files/linguistic-variance","files/variance","files/acoustic","dsvocoder/chiaki_vocoder_2026.12.1"]:
    m=onnx.load(S+f+".onnx"); fl=0; op=Counter(); pre=Counter()
    for g in graphs(m.graph):
        for i in g.initializer:
            n=int(np.prod(i.dims)) if i.dims else 1
            if i.data_type in (1,10,11): fl+=n; pre['.'.join(i.name.split('.')[:2])]+=n
        for n in g.node: op[n.op_type]+=1
    print(f,"float M",round(fl/1e6,2),{k:v for k,v in op.items() if 'Random' in k or k in('Loop','Sin','ConvTranspose','Resize','CumSum','LeakyRelu')})
    print("   ",[(k,round(v/1e6,2)) for k,v in pre.most_common(7)], "in",[i.name for i in m.graph.input],"out",[o.name for o in m.graph.output])
