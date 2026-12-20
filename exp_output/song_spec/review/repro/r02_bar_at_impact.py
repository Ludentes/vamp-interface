# Shows: impact of the bar_at barline bug on scores and selection winners (current code vs a patched bar_at).
import sys, glob, json; sys.path.insert(0, ".")
from scripts.music_spec import spec as S
from scripts.music_spec.score_spec import score, select

def fixed_bar_at(self, t):
    for b in self.bars:
        if b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9:
            return b
    return self.bars[-1]

def run(pattern):
    return [score(S.load_draft(p)) for p in sorted(glob.glob(pattern))]

pools = {"claude_en": "data/song_spec/drafts/claude/en_*.abc", "claude_ru": "data/song_spec/drafts/claude/ru_*.abc",
         "yue2_en": "data/song_spec/drafts/yue2/en_s*.abc", "yue2_ru": "data/song_spec/drafts/yue2/ru_s*.abc",
         "ref": "data/song_spec/reference/silent_night.abc"}
orig = S.Spec.bar_at
for name, pat in pools.items():
    S.Spec.bar_at = orig; a = run(pat)
    S.Spec.bar_at = fixed_bar_at; b = run(pat)
    S.Spec.bar_at = orig
    print(f"== {name}: winner now={select(a)['winner']} fixed={select(b)['winner']}")
    for x, y in zip(a, b):
        if not x["pass"] and not y["pass"]:
            continue
        diffs = {f"{g}.{m}": (x["scores"][g][m], y["scores"][g][m]) for g in x["scores"] for m in x["scores"][g]
                 if abs(x["scores"][g][m] - y["scores"][g][m]) > 1e-4}
        print(f"  {x['name']:8s} pass {x['pass']}->{y['pass']} means {x['means']} -> {y['means']}")
        print(f"           changed: {diffs}")
