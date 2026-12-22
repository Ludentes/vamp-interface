"""Root-cause probe: sung-note timing of each guide score (the MIDI ACE's guide was sung from).
Prints notes, sung seconds, notes per second, median note length, share of notes under 0.25 s, pitch range."""
import sys, statistics, mido
def notes(path):
    m = mido.MidiFile(path); t = 0.0; on = {}; out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0: on[msg.note] = t
        elif msg.type in ('note_off', 'note_on') and msg.note in on:
            out.append((on.pop(msg.note), t - on.get(msg.note, 0) if False else None, msg.note)); out[-1] = (out[-1][0], t - out[-1][0], msg.note)
    return out
for p in sys.argv[1:]:
    n = notes(p); d = [x[1] for x in n]; span = n[-1][0] + n[-1][1] - n[0][0]
    print(f"{p.split('/')[-1][:48]:48s} notes {len(n):4d} span {span:6.1f}s  n/s {len(n)/span:4.2f}  med {statistics.median(d):.2f}s  <0.25s {sum(x<0.25 for x in d)/len(d):.2f}  pitch {min(x[2] for x in n)}-{max(x[2] for x in n)}")
