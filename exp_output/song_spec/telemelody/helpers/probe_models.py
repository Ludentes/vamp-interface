"""Probe: run lyric2rhythm and template2melody on the shipped EN test line and print raw outputs (run from muzic/telemelody/inferrence)."""
from fairseq.models.transformer import TransformerModel
l2b = TransformerModel.from_pretrained('checkpoints/lyric2rhythm_en', checkpoint_file='checkpoint_best.pt', data_name_or_path='data-bin/lyric2rhythm_en')
t2m = TransformerModel.from_pretrained('checkpoints/template2melody', checkpoint_file='checkpoint_best.pt', data_name_or_path='data-bin/template2melody')
syl = open('data/en/test/syllable.txt').readline().strip()
print('SYL', syl)
print('BEATS', l2b.translate(syl, sampling=True, sampling_topk=2, temperature=0.5, beam=1, max_len_a=1, max_len_b=0, min_len=len(syl.split())))
trend = 'MAJ Chord_G: NOT BEAT_0 Chord_G: NOT BEAT_1 Chord_G: NOT BEAT_2 Chord_G: HALF BEAT_3 Chord_C: NOT BEAT_0 Chord_C: NOT BEAT_1 Chord_C: AUT BEAT_2'
print('TREND', trend)
for kw in [dict(beam=1, sampling=True, sampling_topk=10, temperature=0.5), dict(beam=5)]:
    print('NOTES', kw, t2m.translate(trend, max_len_a=4/3, max_len_b=-4/3, min_len=(len(trend.split())-1)*4//3, **kw))
print('src dict sample', [t2m.src_dict[i] for i in range(0, 12)], 'tgt', [t2m.tgt_dict[i] for i in range(0, 8)])
print('encode', t2m.encode(trend))
