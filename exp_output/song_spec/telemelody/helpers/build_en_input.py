"""Build TeleMelody EN inputs (lyric.txt, syllable.txt, chord.txt per section) from a stress-marked lyric file + a .lead's chords transposed to C major."""
# usage: python build_en_input.py LYRICS.txt LEAD.lead OUTDIR SEMITONES_TO_C   (e.g. Eb -> C is -3)
import json, re, sys
import pronouncing

lyr_path, lead_path, outdir, shift = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
VOCAB = set(l.split()[0] for l in open('/home/newub/w/telemelody/muzic/telemelody/training/lyric2rhythm/dict/en/dict.lyric.txt'))
VOWELS = {'aa', 'ae', 'ah', 'ao', 'aw', 'ax', 'ay', 'eh', 'er', 'ey', 'ih', 'iy', 'ow', 'oy', 'uh', 'uw'}
PCN = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
NAME_PC = {n: i for i, n in enumerate(PCN)}
NAME_PC.update({'Db': 1, 'D#': 3, 'Gb': 6, 'G#': 8, 'A#': 10})
MANUAL = {  # words missing from CMUdict
    'dasha': ['d', 'aa1', 'sh', 'ax0'], "dasha's": ['d', 'aa1', 'sh', 'ax0', 'z'],
    'chopin': ['sh', 'ow1', 'p', 'ae0', 'n'],
}

def phones(word):
    w = word.lower()
    if w in MANUAL:
        return MANUAL[w]
    p = pronouncing.phones_for_word(w)
    if not p:
        raise SystemExit(f'no pronunciation for {w!r}; add to MANUAL')
    return p[0].lower().split()

def syllabify(ph, n_target):
    ph = ['ax' if x == 'ah0' else re.sub(r'\d', '', x) for x in ph]  # training dict writes unstressed AH as 'ax'
    nuclei = [i for i, x in enumerate(ph) if x in VOWELS]
    if len(nuclei) != n_target:
        return None
    sylls = []
    for k, v in enumerate(nuclei):
        start = 0 if k == 0 else None
        sylls.append([start, v])
    # boundaries: one intervocalic consonant -> coda of previous; >=2 -> last one is next onset
    cuts = []
    for a, b in zip(nuclei, nuclei[1:]):
        cons = b - a - 1
        cuts.append(a + 1 + (cons if cons <= 1 else cons - 1))
    bounds = [0] + cuts + [len(ph)]
    out = ['_'.join(ph[x:y]) for x, y in zip(bounds, bounds[1:])]
    if not all((t if i == 0 else '@@' + t) in VOCAB for i, t in enumerate(out)):  # try onset-maximal split if it is in vocab
        cuts2 = [a + 1 for a in nuclei[:-1]]
        alt = ['_'.join(ph[x:y]) for x, y in zip([0] + cuts2, cuts2 + [len(ph)])]
        if sum((t if i == 0 else '@@' + t) in VOCAB for i, t in enumerate(alt)) > sum((t if i == 0 else '@@' + t) in VOCAB for i, t in enumerate(out)):
            out = alt
    return out

lines, sections = [], []
for raw in open(lyr_path, encoding='utf-8'):
    raw = raw.strip()
    if not raw or raw.startswith('#') or raw.startswith('lang:'):
        continue
    if raw.startswith('['):
        sections.append([raw.strip('[]'), []]); continue
    words = [re.sub(r"[^\w+\-']", '', w) for w in raw.split()]
    sections[-1][1].append([w for w in words if w.strip("-'")])

chords = {}
cur = None
for raw in open(lead_path, encoding='utf-8'):
    if raw.startswith('% '): cur = raw[2:].strip()
    if raw.startswith('chords:'):
        bars = [b.split()[0] for b in raw[7:].split('|')]
        def conv(c):
            m = re.fullmatch(r'([A-G][b#]?)(.*)', c)
            root, kind = m.group(1), m.group(2)
            kind = {'': '', 'm': 'm', '7': '7', 'maj7': 'maj7', 'm7': 'm7', 'dim': 'dim'}[kind]
            return f'{PCN[(NAME_PC[root] + shift) % 12]}:{kind}'
        chords[cur] = [conv(c) for c in bars]

mapping = []
import os
for name, sec_lines in sections:
    d = f'{outdir}/{name}'
    os.makedirs(d, exist_ok=True)
    lyr_toks, syl_toks = [], []
    for line in sec_lines:
        for w in line:
            our = [s.replace('+', '') for s in w.split('-')]
            plain = ''.join(our).replace("'", "'")
            cands = [MANUAL[plain.lower()]] if plain.lower() in MANUAL else [x.lower().split() for x in pronouncing.phones_for_word(plain.lower())]
            if not cands: raise SystemExit(f'no pronunciation for {plain}')
            sy = next((r for r in (syllabify(c, len(our)) for c in cands) if r), None)
            if sy is None:  # more CMU vowels than our syllables: syllabify fully, then merge the last two until counts match
                ph = cands[0]; nv = sum(1 for x in ph if re.sub(r'\d', '', x) in VOWELS)
                sy = syllabify(ph, nv)
                while len(sy) > len(our): sy = sy[:-2] + [sy[-2] + '_' + sy[-1]]
                print('merged', w, sy)
            for k, s in enumerate(sy):
                tok = s if k == 0 else '@@' + s
                orig = tok
                while tok not in VOCAB and tok.count('_') and tok.rsplit('_', 1)[1] not in VOWELS:  # OOV: trim final consonants
                    tok = tok.rsplit('_', 1)[0]
                if tok != orig: print('trimmed', orig, '->', tok, tok in VOCAB)
                syl_toks.append(tok)
                mapping.append(dict(section=name, word=w, our=our[k], tok=tok, in_vocab=tok in VOCAB))
            lyr_toks.append(plain.lower())
        lyr_toks.append('[sep]'); syl_toks.append('[sep]')
    open(f'{d}/lyric.txt', 'w').write(' '.join(lyr_toks) + '\n')
    open(f'{d}/syllable.txt', 'w').write(' '.join(syl_toks) + '\n')
    open(f'{d}/chord.txt', 'w').write(' '.join(chords[name]) + '\n')
json.dump(mapping, open(f'{outdir}/syllable_map.json', 'w'), indent=1)
oov = [m for m in mapping if not m['in_vocab']]
print(len(mapping), 'syllables;', len(oov), 'out of vocab:', [m['tok'] for m in oov])
