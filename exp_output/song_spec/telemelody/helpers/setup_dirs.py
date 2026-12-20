"""Lay out TeleMelody checkpoints + fairseq dicts under muzic/telemelody/inferrence (regenerates template2melody dicts exactly as gen.py's gen_dictionary does)."""
import itertools, os, shutil, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else '/home/newub/w/telemelody'
INF = f'{ROOT}/muzic/telemelody/inferrence'
CK = f'{ROOT}/ckpt'
TM = f'{ROOT}/muzic/telemelody'

def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)

# lyric2rhythm (EN/ZH): dicts shipped in training/lyric2rhythm/dict/{lang}
for lang in ['en', 'zh']:
    p = f'lyric2rhythm_{lang}'
    link(f'{CK}/lyric2rhythm_{lang}_best.pt', f'{INF}/checkpoints/{p}/checkpoint_best.pt')
    for d in ['lyric', 'beat']:
        link(f'{TM}/training/lyric2rhythm/dict/{lang}/dict.{d}.txt', f'{INF}/data-bin/{p}/dict.{d}.txt')

# template2melody: dicts are not shipped; regenerate (same order as gen.py gen_dictionary)
p = 'template2melody'
link(f'{CK}/template2melody_best.pt', f'{INF}/checkpoints/{p}/checkpoint_best.pt')
os.makedirs(f'{INF}/data-bin/{p}', exist_ok=True)
PCN = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
KINDS = ['', 'm', '+', 'dim', '7', 'maj7', 'm7', 'm7b5']
chords = ['N.C.'] + ['%s:%s' % (PCN[r], k) for r, k in itertools.product(range(12), KINDS)]
bar_max, pos_resolution, duration_max, max_notes_per_bar, beat_note_factor = 256, 4, 4, 2, 4
with open(f'{INF}/data-bin/{p}/dict.notes.txt', 'w') as f:
    for i in range(bar_max): print(f'Bar_{i} 0', file=f)
    for i in range(beat_note_factor * max_notes_per_bar * pos_resolution): print(f'Pos_{i} 0', file=f)
    for i in range(128): print(f'Pitch_{i} 0', file=f)
    for i in range(1, duration_max * pos_resolution + 1): print(f'Dur_{i} 0', file=f)
with open(f'{INF}/data-bin/{p}/dict.trend.txt', 'w') as f:
    for t in ['MAJ', 'MIN'] + [f'Chord_{c}' for c in chords] + ['AUT', 'HALF', 'NOT'] + [f'BEAT_{b}' for b in range(beat_note_factor)]:
        print(t, 0, file=f)
print('ok')
