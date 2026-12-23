"""Same chords, syllables and pitches as the original lead? (rests and durations ignored)"""
def seq(p):
    L = [l.strip() for l in open(p) if l.strip() and not l.startswith(("#", "bpm", "meter", "key", "lyrics", "style", "%"))]
    return [l for l in L if l.startswith("chords")], [tuple(t.split(":")[:2]) for l in L if not l.startswith("chords") for t in l.split() if not t.startswith("~")]
a = seq("data/song_spec/drafts/fundamentals/blues_ru_a1.lead")
for b in (60, 76, 90):
    print(b, seq(f"exp_output/fundamentals_acceptance/spike_blues_phrase/drafts/blues_p{b}.lead") == a, len(a[1]))
