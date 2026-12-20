"""Hand-coded lyric-to-template rules for TeleMelody template2melody: stress-marked lyric file -> per-section template JSON (trend tokens, chords, our eighth-note grid)."""
# usage: python3 ru_template.py LYRICS.txt OUTDIR
# Rules: one note per syllable; eighth-note grid; stressed syllables on beats; the first stressed syllable of a line
# on the line's first downbeat (unstressed syllables before it are a pickup); the line's last stressed syllable on a
# strong beat (1 or 3), then held to the end of the line (>= 2 beats); line ending in ',' or ':' -> HALF on its last note, line
# ending in '.', '!' or '?' -> AUT; every other note NOT. Harmony (C major, transposed to Eb later): per line,
# HALF lines  I .. IV | V ; AUT lines  vi/IV .. V | I  (one chord per bar; templates are C-normalised as in training).
import json, math, os, sys
sys.path.insert(0, '/home/newub/w/vamp-interface')
from scripts.music_spec.lyrics import load_lyrics

lyr_path, outdir = sys.argv[1], sys.argv[2]
lyr = load_lyrics(lyr_path)
raw_lines = [l.strip() for l in open(lyr_path, encoding='utf-8') if l.strip() and not l.startswith('#') and not l.startswith('lang:') and not l.strip().startswith('[')]
assert len(raw_lines) == len(lyr.lines)

def line_end_cadence(text):
    t = text.rstrip(' »"\'')
    return 'HALF' if t.endswith((',', ':', ';', '—', '-')) else 'AUT'

HALF_CHORDS = ['C:', 'A:m', 'F:', 'G:7']        # I vi IV V   -> last bar V
AUT_CHORDS = ['F:', 'D:m', 'G:7', 'C:']         # IV ii V I    -> last bar I

os.makedirs(outdir, exist_ok=True)
sections = {}
t0 = 0  # global position in eighths; bar = 8 eighths
for li, words in enumerate(lyr.lines):
    sec = lyr.section_of_line(li)
    sy = lyr.line_syllables(li)
    stress = [s.stressed for s in sy]
    f = next((i for i, x in enumerate(stress) if x), 0)
    last_st = max((i for i, x in enumerate(stress) if x), default=len(sy) - 1)
    # line downbeat: first bar boundary at or after t0 + pickup length
    pickup = f
    down = math.ceil((t0 + pickup) / 8) * 8
    pos = [down - pickup + i for i in range(pickup)]
    p = down
    for i in range(f, len(sy)):
        if i == last_st and i != f:
            p = math.ceil(p / 4) * 4                           # last stress on a strong beat (beat 1 or 3)
        elif stress[i] and p % 2:
            p += 1                                          # stressed syllables on beats
        pos.append(p)
        p += 1
    # hold: the line ends at the bar after the last note start, at least 2 beats after it
    end = math.ceil((pos[-1] + 4) / 8) * 8
    cad = line_end_cadence(raw_lines[li])
    nbars = (end - down) // 8
    prog = (HALF_CHORDS if cad == 'HALF' else AUT_CHORDS)
    bar_chords = (prog[:-2][:max(0, nbars - 2)] + prog[-2:])[-nbars:] if nbars >= 2 else prog[-1:]
    while len(bar_chords) < nbars:
        bar_chords = [prog[0]] + bar_chords
    notes = []
    for i, (s, q) in enumerate(zip(sy, pos)):
        bar_i = max(0, (q - down) // 8)
        chord = bar_chords[min(bar_i, nbars - 1)] if q >= down else bar_chords[0]
        nxt = pos[i + 1] if i + 1 < len(pos) else end
        tok = cad if i == len(sy) - 1 else 'NOT'
        notes.append(dict(syl=s.text, stressed=s.stressed, word=s.word, pos8=q, dur8=nxt - q, chord=chord, cad=tok, beat=(q % 8) // 2))
    sections.setdefault(sec, []).append(dict(line=li, cadence=cad, bar_chords=bar_chords, start=down, end=end, notes=notes))
    t0 = end

for sec, lines in sections.items():
    notes = [n for l in lines for n in l['notes']]
    trend = ['MAJ'] + [x for n in notes for x in (f"Chord_{n['chord']}", n['cad'], f"BEAT_{n['beat']}")]
    align = [i for i, n in enumerate(notes) if i == 0 or n['word'] != notes[i - 1]['word']]
    json.dump(dict(section=sec, trend=' '.join(trend), chords=[n['chord'] for n in notes], align_idxs=align, lines=lines),
              open(f'{outdir}/{sec}.template.json', 'w'), ensure_ascii=False, indent=1)
    print(sec, len(notes), 'notes'); print(' '.join(trend))
