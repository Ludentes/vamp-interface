"""Dump inputs/outputs, opset and op histogram of every ONNX in the installed DiffSinger voicebanks.
Usage: python -I dump_onnx.py <singers_dir> > onnx_io.txt"""
import sys, pathlib, collections, onnx
root = pathlib.Path(sys.argv[1])
def shp(t):
    d = t.type.tensor_type
    dims = [x.dim_param or str(x.dim_value) for x in d.shape.dim]
    return f"{onnx.TensorProto.DataType.Name(d.elem_type).lower()}[{','.join(dims)}]"
for p in sorted(root.rglob("*.onnx")):
    m = onnx.load(str(p), load_external_data=False)
    ops = collections.Counter(n.op_type for n in m.graph.node)
    loops = sum(v for k, v in ops.items() if k in ("Loop", "If", "Scan"))
    nparams = sum(int(__import__("numpy").prod(i.dims)) for i in m.graph.initializer)
    print(f"== {p.relative_to(root)}  opset={[o.version for o in m.opset_import]} params={nparams/1e6:.1f}M nodes={len(m.graph.node)} loop/if={loops}")
    for i in m.graph.input: print("   in ", i.name, shp(i))
    for o in m.graph.output: print("   out", o.name, shp(o))
    md = {x.key: x.value[:200] for x in m.metadata_props}
    if md: print("   meta", md)
