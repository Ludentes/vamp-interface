"""Convert a newer-fairseq checkpoint (args=None, cfg=...) to fairseq-0.10.2 form (args=Namespace) so 0.10.2 can load it."""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
s = torch.load(src, map_location='cpu')
if s.get('args') is None and s.get('cfg') is not None:
    cfg = s['cfg']
    ns = cfg['task']  # full training-args Namespace (has source_lang/target_lang/arch)
    for k, v in vars(cfg['model']).items():
        if not hasattr(ns, k):
            setattr(ns, k, v)
    s['args'] = ns
    del s['cfg']
torch.save(s, dst)
print('wrote', dst, s['args'].arch, s['args'].source_lang, s['args'].target_lang)
