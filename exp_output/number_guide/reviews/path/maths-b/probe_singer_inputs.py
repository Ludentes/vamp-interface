import glob, onnx
for p in sorted(glob.glob("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Chiaki/**/*.onnx",recursive=True)):
    try: m=onnx.load(p,load_external_data=False); print(p.split("Chiaki/")[1],[i.name for i in m.graph.input])
    except Exception as e: print(p,e)
