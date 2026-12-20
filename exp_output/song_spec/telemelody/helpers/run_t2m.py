"""Run TeleMelody template2melody alone on a template JSON (from ru_template.py) and write raw.json in run_en.py's format; run from muzic/telemelody/inferrence with PYTHONPATH=.."""
# usage: run_t2m.py TEMPLATE.json OUT_raw.json SEED
import json, random, sys, time
import numpy, torch
from fairseq.models.transformer import TransformerModel
sys.path.insert(0, '/home/newub/w/vamp-interface/exp_output/song_spec/telemelody/helpers')
from run_en import adapt_e  # same post-processing as the EN pipeline (octave clamp 60-83, 16th cleanup, no rest inside a word, drop empty bars)
from utils import enc_vel, enc_ts, enc_tpo

tpl_path, out_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
random.seed(seed); torch.manual_seed(seed); numpy.random.seed(seed)
tpl = json.load(open(tpl_path))
t0 = time.time()
t2m = TransformerModel.from_pretrained('checkpoints/template2melody', checkpoint_file='checkpoint_best.pt', data_name_or_path='data-bin/template2melody')
t_load = time.time() - t0
trend = tpl['trend']
n = (len(trend.split()) - 1) // 3
t1 = time.time()
notes = t2m.translate(trend, sampling=True, sampling_topk=10, temperature=0.5, max_len_a=4 / 3, max_len_b=-4 / 3,
                      min_len=(len(trend.split()) - 1) * 4 // 3, beam=1)
t_gen = time.time() - t1
items, target, i = [], ['Bar', 'Pos', 'Pitch', 'Dur'], 0
for it in notes.split():
    if it.split('_')[0] == target[i]:
        items.append(it); i = (i + 1) % 4
e = [int(''.join(filter(str.isdigit, x))) for x in items]
e = [(e[k], e[k + 1], 0, e[k + 2], e[k + 3], enc_vel(127), enc_ts((4, 4)), enc_tpo(80.0)) for k in range(0, len(e) // 4 * 4, 4)]
mb = min(x[0] for x in e)
e = sorted(tuple(v - mb if j == 0 else v for j, v in enumerate(x)) for x in e)
print('model notes', len(e), 'template notes', n)
e = e[:n]
assert len(e) == n, 'model produced fewer notes than template slots'
e = adapt_e(e, tpl['align_idxs'])
json.dump([dict(song=0, trend=trend, notes=notes, align_idxs=tpl['align_idxs'], chords=tpl['chords'],
                final_e=[list(map(int, x)) for x in e], seed=seed, load_s=round(t_load, 2), gen_s=round(t_gen, 2))],
          open(out_path, 'w'), indent=1, ensure_ascii=False)
print('load %.2fs gen %.2fs' % (t_load, t_gen))
