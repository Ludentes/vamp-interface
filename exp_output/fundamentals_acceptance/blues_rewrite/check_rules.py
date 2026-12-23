"""Every sung syllable's length in seconds, and the brief's hard rules on the compiled draft.
Usage (repo root): .venv-music/bin/python exp_output/fundamentals_acceptance/blues_rewrite/check_rules.py DRAFT.abc
Word melody (review round 2): inside a word, the unstressed syllable right after the stressed one may not be sung higher;
the one right before it may be higher only if the stressed syllable is on a beat (not pushed) and at least twice as long.
Seconds are as sung: after the 2:1 shuffle, not as written. Adapted from jazz_rewrite/check_rules.py.
Two stricter tests of ours: no phrase ends on a note shorter than 0.4 s (a stab; the jazz said a quarter, 0.45 s there); no single-note phrase."""
import re
import statistics as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.music_spec.lyrics import dictionary_problems  # noqa: E402
from scripts.music_spec.spec import load_draft, syllable_tokens  # noqa: E402
from scripts.music_symbolic.score import choose_transpose  # noqa: E402
from scripts.music_symbolic.feel import SHUFFLE_RATIO  # noqa: E402


def sung(q):
    """A written position (quarters) after the shuffle: the half-beat moves to two thirds."""
    x, a = q % 1, SHUFFLE_RATIO / (1 + SHUFFLE_RATIO)
    return q - x + (2 * a * x if x <= .5 else a + (x - .5) * 2 * (1 - a))


sp = load_draft(sys.argv[1]); E = 1e-6; bad = []; warn = []
toks = syllable_tokens(sp); syl = sp.lyrics.syllables; felt = sp.felt_onsets(); spq = sp.seconds(1)
assert len(toks) == len(syl)
R = []
for (t, n, run), s in zip(toks, syl):
    R.append(dict(t=t, p=n.pitch, on=n.onset, end=run[-1].onset + run[-1].dur, s=s, push=id(n) in felt, line=s.line,
                  w=sp.metric_weight(felt.get(id(n), n.onset))))
for i, r in enumerate(R):
    r["sec"] = (sung(r["end"]) - sung(r["on"])) * spq
    r["before"] = (r["on"] - R[i - 1]["end"]) if i else 9
    r["after"] = (R[i + 1]["on"] - r["end"]) if i + 1 < len(R) else 9
    name = f"line {r['line'] + 1} '{r['t']}'"
    if r["sec"] > (1.2 if r["s"].line_end else 1.0) + E: bad.append(f"{name}: {r['sec']:.2f} s is too long")
    if i + 1 < len(R) and r["before"] > E and r["after"] <= E and sung(R[i + 1]["end"]) - sung(R[i + 1]["on"]) > 3 * (sung(r["end"]) - sung(r["on"])) + E:
        bad.append(f"{name}: lone short note between a rest and a note over 3x its length")
    if r["before"] > E and r["after"] > E: bad.append(f"{name}: a phrase of one note")
    if r["after"] > E and r["sec"] < .4: bad.append(f"{name}: phrase ends on a stab shorter than 0.4 s")
    if r["s"].line_end and i + 1 < len(R) and not 4 <= r["after"] <= 8: bad.append(f"{name}: the band's answer is {r['after']:g} beats")
    if not r["s"].line_end and r["after"] > 1.5 + E: bad.append(f"{name}: a hole of {r['after']:g} beats inside the line")
    if r["s"].stressed and r["w"] < .5: bad.append(f"{name}: stressed off the beat without a push")
    off = abs(r["on"] % 1) > E
    if off and r["end"] - r["on"] <= .5 + E:
        c = max((len(x) for x in re.findall(r"[бвгджзйклмнпрстфхцчшщ]+", re.sub("[ьъ]", "", r["t"]))), default=0)
        if c > 1: warn.append(f"{name}: consonant cluster on an off-beat eighth ({r['sec']:.2f} s)")
    print(f"line {r['line']+1:2d}  q{r['on']:6.1f}  beat {r['on'] % 4 + 1:3.1f}  {r['t']:6s} {'stress' if r['s'].stressed else '      '} "
          f"{'push' if r['push'] else '    '} {r['sec']:.2f} s" + (f"   rest {r['after']*spq:.2f} s" if 0 < r['after'] < 9 else ""))
for a, b in zip(R, R[1:]):   # word melody: pitch must not pull the stress to a neighbour
    if a["s"].word != b["s"].word or a["s"].stressed == b["s"].stressed: continue
    hi, lo = (b, a) if a["s"].stressed else (a, b)   # (unstressed, stressed)
    if hi["p"] > lo["p"] and (hi is b or lo["push"] or lo["sec"] < 2 * hi["sec"] - E):
        bad.append(f"line {a['line'] + 1} '{a['t']}-{b['t']}': the unstressed '{hi['t']}' is sung higher than the stressed '{lo['t']}'")
rates, ph = [], []
for r in R:
    ph.append(r)
    if r["after"] > E:
        k = len(ph) / ((sung(ph[-1]["end"]) - sung(ph[0]["on"])) * spq); rates.append(k)
        if not 2 <= k <= 4: bad.append(f"line {r['line']+1}: phrase at {k:.2f} syllables/s")
        ph = []
d = [r["sec"] for r in R]; P = [n.pitch for n in sp.notes]; sh = choose_transpose(P, target_median=67)
if min(P) + sh < 64: bad.append(f"--tessitura 67 (shift {sh}) leaves the lowest note at MIDI {min(P)+sh}, below E4 (64)")
if max(P) - min(P) > 16: bad.append("range over an octave plus a third")
bad += dictionary_problems(sp.lyrics)
ns = [r for r in R if r["s"].stressed]
print(f"\nbpm {sp.bpm}; {len(R)} syllables; median {st.median(d):.2f} s, mean {st.mean(d):.2f}, shortest {min(d):.2f}, longest {max(d):.2f}")
print(f"share of sung time on syllables > 1 s: {sum(x for x in d if x > 1 + E)/sum(d):.0%}; > 0.7 s: {sum(x for x in d if x > .7)/sum(d):.0%}")
spans = [(min(r["on"] for r in R if r["line"] == k), max(r["end"] for r in R if r["line"] == k)) for k in sorted({r["line"] for r in R})]
print("sung bars per line", " ".join(f"{(b - a) / 4:.2f}" for a, b in spans), "; band answer s", " ".join(f"{(c[0] - b[1]) * spq:.1f}" for b, c in zip(spans, spans[1:])))
print(f"phrase rates {min(rates):.2f}-{max(rates):.2f} syllables/s; rests {min(r['after'] for r in R if r['after']>E)*spq:.2f}-{max(r['after'] for r in R if r['after']<9)*spq:.2f} s")
print(f"stresses {len(ns)}: on beats {sum(not r['push'] and r['w']>=.5 for r in ns)} (1 or 3: {sum(not r['push'] and r['w']>=.75 for r in ns)}), pushed {sum(r['push'] for r in ns)} ({sum(r['push'] for r in ns)/len(ns):.0%})")
print(f"range MIDI {min(P)}-{max(P)} ({max(P)-min(P)} st); --tessitura 67: shift {sh:+d}, range {min(P)+sh}-{max(P)+sh}, median {sorted(P)[len(P)//2]+sh}")
print("HARD RULES:", "all pass" if not bad else f"{len(bad)} broken")
for x in bad: print("  -", x)
print(f"notes, not hard rules: {len(warn)}")
for x in warn: print("  -", x)
sys.exit(bool(bad))
