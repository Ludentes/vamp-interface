"""English: frequent-word pairs that the sound rule calls the same although CMU phones (with stress) differ."""
import sys, collections, itertools; sys.path.insert(0, ".")
import pronouncing
from scripts.music_eval import sounds as S
from scripts.music_eval.textnorm import normalise as N
def t(a, b): r = S.compare([a], N(b, "en"), "en"); print(f"{a} | {b} -> lost {r['lost_words']} same {r['same_sound_words']} {r['word_recall_sound']}")
for a, b in [("we'll go there","we will go there"),("we'll go there","well go there"),("he'll go","hell go"),("go in there","go an there"),("go in there","go on there"),("walk in and out","walk an an out"),("walk in the sun","walk on the sun"),("take us home","take is home"),("read the red book","red the read book"),("we're here","were hear"),("a man in love","a men in love"),("the singer sang","the singa sang"),("four o'clock","for a clock"),("dance with 'em","dance with them"),("umka's at ten","um cause at ten"),("the runner fell","the run a fell"),("just a second","justice second"),("i'm in","im an"),("some fun","some fan"),("the letter","the let a"),("does it","does at"),("turn it off","turn at off"),("a museum","the museum"),("is it but","as it bit")]: t(a, b)
G = collections.defaultdict(set)
for w in set(open("/usr/share/dict/words").read().split()) if __import__("os").path.exists("/usr/share/dict/words") else {w for w, _ in pronouncing.pronunciations}:
    p = pronouncing.phones_for_word(w.lower())
    if p and w.isalpha() and w.islower(): G[tuple(tuple(x)[0] for x in S._en(w))].add((w, p[0]))
bad = [v for v in G.values() if len({p for _, p in v}) > 1]; print(len(bad), "groups whose first pronunciations differ");
for w in ("in","an","it","at","is","but","bit","him","ham","hum","us","sun","son","her","fur","turn","river","runner","roses","rosas","been","bun","just","gist","and","end","the","this","thus","did","dud","if","of","will","well"): print(w, pronouncing.phones_for_word(w), [sorted(x)[0] for x in S._en(w)])
for v in [x for x in bad if min(len(w) for w, _ in x) <= 6][:60]: print("  ", sorted(v)[:4])
