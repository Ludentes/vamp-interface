# probe 1: word-initial unstressed о/а re-derived as schwa "ay" (zero_ru and Russian phonology: initial -> "a")
import sys; sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_symbolic import stress
# оборона, G2P (hypothetically) stresses syllable 1 "бо"; the mark is on "ро" (index 2)
raw = ["a", "b", "oo", "r", "ay", "n", "ay"]
isv = [p in stress.RU_STRESSED or p in {"a", "ay", "i", "y", "u"} for p in raw]
print(stress.ru_rewrite(raw, isv, ["о", "бо", "ро", "на"], 2))
# recorded G2P for оживёт keeps initial "a" two syllables before the stress:
print("zero_ru reference: оживёт = a zh y vv jo t")
