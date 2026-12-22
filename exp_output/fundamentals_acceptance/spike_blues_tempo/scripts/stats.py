"""spike_blues_tempo: seconds per line, syllable and note rates per arm (guide score MIDI + lyrics), mix swing medians per arm, guide harness numbers.
Line = 4 bars (16 beats). Sung span = first note on to last note off of the sung score MIDI. FAST's guide is the b0 guide stretched x1.5 (MIDI scaled 1/1.5)."""
import json, re, statistics as st, mido
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; W = R + "spike_blues_words/"; T = R + "spike_blues_tempo/"
M = {"b0": (R + "spike_thin_band/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full_score_sung.mid", 1.0, 60),
     "fast": (R + "spike_thin_band/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full_score_sung.mid", 1.5, 90),
     "t76": (T + "guides/blues_t76_tr1_pexp60fixvib_acc-none_full_score_sung.mid", 1.0, 76),
     "t90": (T + "guides/blues_t90_tr1_pexp60fixvib_acc-none_full_score_sung.mid", 1.0, 90)}
def notes(path):
    mf = mido.MidiFile(path); out = []; on = {}
    for tr in mf.tracks:
        pass
    t = 0.0
    for m in mf:   # iterates in seconds with tempo applied
        t += m.time
        if m.type == "note_on" and m.velocity > 0: on[(m.channel, m.note)] = t
        elif m.type in ("note_off", "note_on") and (m.channel, m.note) in on: out.append((on.pop((m.channel, m.note)), t))
    return out
txt = open(R + "lyrics/umka_blues.ru.txt").read().lower()
lines = [l for l in txt.splitlines() if l.strip() and not l.strip().startswith("[")]
syl = sum(len(re.findall("[аеёиоуыэюя]", l)) for l in lines)
print("lyric lines", len(lines), "syllables (sung once through)", syl)
print("| arm | bpm | seconds per line (4 bars) | sung span s | notes | notes/s | syllables/s (lyrics vowels / span) | mix swing median (covers) | guide swing |\n|---|---|---|---|---|---|---|---|---|")
for a, (p, f, bpm) in M.items():
    n = notes(p)
    a0 = min(x[0] for x in n) / f; a1 = max(x[1] for x in n) / f; span = a1 - a0
    sw = ""
    try:
        d = json.load(open(T + f"results/swing_{a}.json")); sw = f"{st.median(v['ratio'] for v in d.values()):.2f}"
    except Exception: pass
    print(f"| {a} | {bpm} | {16*60/bpm:.1f} | {span:.1f} | {len(n)} | {len(n)/span:.2f} | {syl/span:.2f} | {sw} | |")
