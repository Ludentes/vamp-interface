"""Probe: assemble() -> compose.build() -> from_abc() + attach_sidecar() round trip on the real RU and EN
lyrics, in 6/8, 3/4 and 4/4, keys Ebm / F#m / Bb, with notes tied across barlines, melismas and rests.
Checks that every note comes back with the pitch, onset, duration and token the artifacts asked for."""
import itertools
from _common import staged
from scripts.music_spec.compose import build
from scripts.music_spec.spec import attach_sidecar, from_abc
from scripts.music_spec.lyrics import load_lyrics

SCALES = {"Ebm": ["Eb4", "F4", "Gb4", "Ab4", "Bb4", "B4", "D5", "Eb5"],
          "F#m": ["F#4", "G#4", "A4", "B4", "C#5", "D5", "E#5", "F#5"],
          "Bb": ["Bb3", "C4", "D4", "Eb4", "F4", "G4", "A4", "Bb4"]}
ok = True
for lang, meter, key in itertools.product(["ru", "en"], ["6/8", "3/4", "4/4"], SCALES):
    path = staged.REPO / f"data/song_spec/lyrics/umka.{lang}.txt"
    L = staged.facts(path)
    bar = staged.METERS[meter] / 4
    bars = 4 if bar < 8 else 3
    total = bars * bar
    rh, pit, harm = [], [], []
    cyc = itertools.cycle(SCALES[key])
    for l in L:
        n = len(l.tokens)
        durs = [bar + 1] + [1.0] * (n - 2)              # first note tied across the first barline
        left = total - sum(durs)
        last = max(1.0, left - 3)
        toks = [f"{d:g}" for d in durs] + [f"{last:g}", "_1"] + ([f"~{left - last - 1:g}"] if left - last - 1 > 0 else [])
        assert sum(float(t.lstrip("_~")) for t in toks) == total, (toks, total)
        rh.append({"rhythm": " ".join(toks)})
        pit.append({"pitches": " ".join(next(cyc) for _ in range(n + 1))})
        harm.append({"chords": " | ".join([key.rstrip("m") + ("m" if key.endswith("m") else "")] * bars)})
    a = {"plan": {"meter": meter, "key": key, "bpm": 66, "climax_line": 0,
                  "lines": [{"bars": bars, "group": chr(65 + i)} for i in range(len(L))]},
         "harmony": {"lines": harm}, "rhythm": {"lines": rh}, "surface": {"lines": pit}}
    want = []
    t0 = 0.0
    for line, _ in staged.surface_notes(L, a):
        for t, d, p, kind, si in line:
            if p is not None:
                want.append((t0 + t, d, p))
        t0 += total
    abc, side = build(staged.assemble(L, a, str(path.relative_to(staged.REPO))))
    sp = attach_sidecar(from_abc(abc), side, load_lyrics(path))
    got = [(n.onset * 2, n.dur * 2, n.pitch) for n in sp.notes]   # quarters -> eighths
    toks_ok = [norm for norm in side["lines"]] == [" ".join(l.tokens[:-1] + [l.tokens[-1], "_"]) for l in L]
    same = got == want
    ok &= same and toks_ok
    print(f"{lang} {meter} {key}: notes {len(got)}/{len(want)} match={same} tokens_match={toks_ok}")
    if not same:
        for g, w in zip(got, want):
            if g != w:
                print("   first diff got", g, "want", w)
                break
print("ALL OK" if ok else "MISMATCH")
