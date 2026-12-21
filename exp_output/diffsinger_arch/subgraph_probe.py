"""List nodes whose names start with given prefixes (custom grafted subgraphs) and trace a named input's consumers.
Usage: python -I subgraph_probe.py <onnx> <prefix,prefix> [trace_input]"""
import sys, collections, onnx
m = onnx.load(sys.argv[1], load_external_data=False)
prefs = sys.argv[2].split(",")
nodes = [n for n in m.graph.node if any(n.name.startswith(p) for p in prefs)]
print("nodes with prefixes", prefs, len(nodes), collections.Counter(n.op_type for n in nodes).most_common(20))
for n in nodes[:400]:
    print("  ", n.op_type, n.name, list(n.input)[:3], "->", list(n.output)[:2])
if len(sys.argv) > 3:
    t = sys.argv[3]; frontier = {t}; seen = set()
    cons = collections.defaultdict(list)
    for n in m.graph.node:
        for i in n.input: cons[i].append(n)
    for depth in range(8):
        nxt = set()
        for x in frontier:
            for n in cons[x]:
                if n.name in seen: continue
                seen.add(n.name); print(f"   d{depth} {n.op_type} {n.name}"); nxt |= set(n.output)
        frontier = nxt
