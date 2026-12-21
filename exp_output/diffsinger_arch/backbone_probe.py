"""Infer backbone and sampler family of DiffSinger ONNX exports from initializer and node names.
Usage: python -I backbone_probe.py <onnx>..."""
import sys, collections, re, onnx
for p in sys.argv[1:]:
    m = onnx.load(p, load_external_data=False)
    names = [i.name for i in m.graph.initializer] + [n.name for n in m.graph.node]
    def walk(g, acc):
        for n in g.node:
            acc.append(n.name)
            for a in n.attribute:
                if a.g and a.g.node: walk(a.g, acc); acc.extend(i.name for i in a.g.initializer)
    walk(m.graph, names)
    pref = collections.Counter(".".join(re.split(r"[./]", x.strip("/"))[:3]) for x in names if x)
    keys = ["residual_layers","wavenet","lynx","LYNX","conformer","aux_decoder","convnext","ConvNeXt","reflow","velocity","diffusion","denoise_fn","spec_min","glu","Glu","noise_list","t_start","depth"]
    hits = {k: sum(k in x for x in names) for k in keys}
    print("==", p); print("   hits", {k:v for k,v in hits.items() if v})
    print("   top prefixes", pref.most_common(12))
