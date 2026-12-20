"""Probe: does template2melody follow the chord token? Pitch-class histogram per constant-chord template (checks our regenerated dict order)."""
import collections, random, torch
from fairseq.models.transformer import TransformerModel
t2m = TransformerModel.from_pretrained('checkpoints/template2melody', checkpoint_file='checkpoint_best.pt', data_name_or_path='data-bin/template2melody')
PC = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
for mode, chord in [('MAJ', 'C:'), ('MAJ', 'F:'), ('MAJ', 'G:7'), ('MAJ', 'A:m'), ('MAJ', 'D:m'), ('MIN', 'A:m'), ('MIN', 'E:7')]:
    h = collections.Counter()
    for seed in range(5):
        random.seed(seed); torch.manual_seed(seed)
        toks = [mode]
        for bar in range(4):
            for b in range(4):
                toks += [f'Chord_{chord}', 'AUT' if (bar, b) == (3, 0) else 'NOT', f'BEAT_{b}']
                if (bar, b) == (3, 0): break
        trend = ' '.join(toks)
        out = t2m.translate(trend, sampling=True, sampling_topk=10, temperature=0.5, beam=1, max_len_a=4/3, max_len_b=-4/3, min_len=(len(toks)-1)*4//3)
        for t in out.split():
            if t.startswith('Pitch_'): h[PC[int(t[6:]) % 12]] += 1
    print(mode, chord, h.most_common(6))
