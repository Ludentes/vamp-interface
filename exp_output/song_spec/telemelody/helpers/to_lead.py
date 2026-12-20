"""Convert TeleMelody note lists (raw.json: final_e + per-note template chords, C-normalised) into our .lead format, one syllable per note."""
# usage: python3 to_lead.py OUT.lead LYRICS.txt KEY SHIFT BPM RAW_SECTION1.json[:section] [RAW_SECTION2.json[:section] ...] [--octave N] [--header "comment"]
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, '/home/newub/w/vamp-interface')
from scripts.music_spec.lyrics import load_lyrics  # read-only use of the repo parser

PCN_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
NAME_PC = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
KIND = {'': '', 'm': 'm', '7': '7', 'maj7': 'maj7', 'm7': 'm7', 'dim': 'dim', 'm7b5': 'm7b5', '+': 'aug'}

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('lyrics'); ap.add_argument('key'); ap.add_argument('shift', type=int); ap.add_argument('bpm')
ap.add_argument('raws', nargs='+'); ap.add_argument('--octave', type=int, default=0); ap.add_argument('--header', default='')
ap.add_argument('--grid', action='store_true', help='raw spec is RAW.json:section:TEMPLATE.json; keep model pitches, use our template rhythm grid')
a = ap.parse_args()

def pname(midi):
    return f'{PCN_FLAT[midi % 12]}{midi // 12 - 1}'

def cname(ch):
    if ch in (None, 'N.C.'):
        return None
    root, kind = ch.split(':')
    return PCN_FLAT[(NAME_PC[root] + a.shift) % 12] + KIND[kind]

def fmt(x):  # sixteenths -> eighths string
    v = x / 2
    return str(int(v)) if v == int(v) else str(v)

lyr = load_lyrics(a.lyrics)
sec_of_line = {}
for li in range(len(lyr.lines)):
    sec_of_line[li] = lyr.section_of_line(li)
out = [f'# {a.header}' if a.header else '# TeleMelody draft (converted by exp_output/song_spec/telemelody/helpers/to_lead.py)',
       '# one note per syllable (TeleMelody emits exactly one note per input syllable); chords = the template chords',
       'meter: 4/4', f'key: {a.key}', f'bpm: {a.bpm}', f'lyrics: {a.lyrics}']
for spec in a.raws:
    parts = spec.split(':')
    path, sec = parts[0], parts[1] if len(parts) > 1 else None
    raw = json.load(open(path))[0]
    e = raw['final_e']            # [bar, pos16, 0, pitch, dur16, ...]
    if a.grid:  # our rhythm (eighth grid from ru_template.py), model pitches
        g = [n for l in json.load(open(parts[2]))['lines'] for n in l['notes']]
        off = (g[0]['pos8'] // 8) * 8
        e = [[(n['pos8'] - off) // 8, (n['pos8'] - off) % 8 * 2, 0, x[3], n['dur8'] * 2] for n, x in zip(g, e)]
    chords = raw['chords']        # template chord per note (C-normalised)
    lines = [li for li in range(len(lyr.lines)) if sec_of_line[li] == sec]
    sylls = [s for s in lyr.syllables if s.line in lines]
    assert len(e) == len(sylls), f'{path}: {len(e)} notes for {len(sylls)} syllables'
    # chord per half bar, as infer_en does: first note in a half bar sets it, then fill forward
    nbars = max(n[0] for n in e) + 1 + (1 if e[-1][1] + e[-1][4] > 16 else 0)
    halves = [None] * (2 * nbars)
    for (bar, pos, _, p, d, *rest), ch in zip(e, chords):
        h = 2 * bar + (1 if pos >= 8 else 0)
        if halves[h] is None:
            halves[h] = ch
    for i in range(len(halves)):
        if halves[i] is None:
            halves[i] = halves[i - 1] if i else next(c for c in halves if c)
    bars = []
    for b in range(nbars):
        x, y = cname(halves[2 * b]), cname(halves[2 * b + 1])
        bars.append(x if x == y else f'{x} {y}')
    out.append(f'% {sec}')
    out.append('chords: ' + ' | '.join(bars))
    t = 0
    cur_line, toks = None, []
    for (bar, pos, _, p, d, *rest), s in zip(e, sylls):
        start = 16 * bar + pos
        if s.line != cur_line:
            if toks: out.append(' '.join(toks))
            toks, cur_line = [], s.line
        if start > t:
            toks.append(f'~:{fmt(start - t)}')
        elif start < t:
            raise SystemExit(f'overlap at {bar}:{pos}')
        toks.append(f'{s.text}:{pname(p + a.shift + 12 * a.octave)}:{fmt(d)}')
        t = start + d
    if t < 16 * nbars:
        toks.append(f'~:{fmt(16 * nbars - t)}')
    out.append(' '.join(toks))
Path(a.out).write_text('\n'.join(out) + '\n', encoding='utf-8')
print('wrote', a.out)
