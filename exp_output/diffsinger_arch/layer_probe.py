"""Layer structure of DiffSinger acoustic/variance ONNX: initializer names+shapes (incl. Loop/If subgraphs),
grouped by module, plus which graph inputs feed which module (first consumer node names).
Usage: python -I layer_probe.py <onnx> [--full]"""
import sys, re, collections, onnx
p = sys.argv[1]; full = "--full" in sys.argv
m = onnx.load(p, load_external_data=False)
inits = []
def walk(g, depth=0):
    for i in g.initializer: inits.append((i.name, list(i.dims)))
    for n in g.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH: walk(a.g, depth+1)
walk(m.graph)
print("==", p, "initializers:", len(inits))
groups = collections.OrderedDict()
for name, dims in inits:
    key = re.sub(r"\.(\d+)\.", ".N.", name)
    key = re.sub(r"(onnx::\w+?)_\d+$", r"\1", key)
    groups.setdefault(key, []).append(dims)
for k, v in groups.items():
    if full or not k.startswith("onnx::"):
        print(f"   {k}  x{len(v)}  {v[0]}")
# consumers of graph inputs (top level)
cons = collections.defaultdict(list)
for n in m.graph.node:
    for i in n.input: cons[i].append(f"{n.op_type}:{n.name}")
for gi in m.graph.input:
    print("   input", gi.name, "->", cons[gi.name][:4])
# unnamed big initializers: shape histogram
h = collections.Counter(tuple(d) for k, d in inits if k.startswith("onnx::") or "/" in k)
print("   unnamed-init shapes (top):", h.most_common(12))
