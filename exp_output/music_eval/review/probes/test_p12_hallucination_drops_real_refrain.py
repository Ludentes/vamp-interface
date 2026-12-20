"""PROBE (FAILS = design bug, low): hallucinated() drops any clip of >= 8 words where one word is > 40 %, so a
genuine refrain ('Umka, Umka, Umka, Umka, ...' / 'la la la') in the lyrics is thrown away as a 'repetition loop'
and its words count as missed. The filter should only fire when the repetition is not in the reference lyrics."""
from scripts.music_eval.textnorm import hallucinated, normalise


def test_refrain_from_lyrics_is_not_dropped():
    clip = normalise("Umka, Umka, Umka, Umka, come and play with me", "en")
    assert hallucinated(clip, "en") is None
