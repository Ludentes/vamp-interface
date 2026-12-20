"""Where do ReLyMe's POS-based rules conflict with the lexical stress marks in our lyric files?
Counts, over all scorable drafts (section mode): aux-on-strong violations whose syllable carries lexical stress
(ReLyMe wants it off the beat, stress wants it on), and keyword-on-weak violations on unstressed syllables of
polysyllabic keywords (ReLyMe wants every keyword syllable on a strong beat).
Run with the spaCy env: see run_relyme.sh (replace the module with this script, python without -I)."""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import relyme_score as R  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402

taggers = {}
tot = Counter()
words_aux_stressed = Counter()
for p in sorted(glob.glob(str(REPO / "data/song_spec/drafts/*/*.abc"))):
    spec = load_draft(p)
    side = json.loads(Path(p).with_suffix(".lyrics.json").read_text())
    text = (REPO / side["lyrics"]).read_text()
    lang = spec.lyrics.lang
    taggers.setdefault(lang, R.spacy_tagger(lang))
    try:
        song = R.from_spec(spec, text, taggers[lang])
    except ValueError:
        continue
    for s in song.syls:
        w = song.words[s.word]
        if w.aux and s.strong:
            tot[f"{lang} aux_on_strong"] += 1
            if s.stressed:
                tot[f"{lang} aux_on_strong & lexically stressed"] += 1
                words_aux_stressed[f"{lang}:{w.text}:{w.pos}"] += 1
        if w.keyword and not s.strong:
            tot[f"{lang} key_on_weak"] += 1
            if not s.stressed and len(w.syls) > 1:
                tot[f"{lang} key_on_weak & unstressed syllable of polysyllable"] += 1
print(json.dumps({"counts": dict(sorted(tot.items())), "stressed_aux_words": words_aux_stressed.most_common(20)},
                 ensure_ascii=False, indent=1))
