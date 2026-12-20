"""Probe: facts() rebuilds raw lines with its own filter, which differs from parse_lyrics(): it tests
startswith('#'/'[') on the UNstripped line, and keeps punctuation-only lines that parse_lyrics drops. Either
shifts every later end_punct onto the wrong line (the comma/PAC rule then judges the wrong line)."""
from _common import staged, lyric

cases = {
    "indented comment": "lang: en\n[verse]\nThe l+ight is l+ow,\n  # a note\nThe n+ight is l+ong.\nThe d+ay is d+one!\n",
    "dash-only line": "lang: en\n[verse]\nThe l+ight is l+ow,\n—\nThe n+ight is l+ong.\nThe d+ay is d+one!\n",
    "indented header": "lang: en\n [verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\nThe d+ay is d+one!\n",
}
for name, text in cases.items():
    L = staged.facts(lyric(text, name.replace(" ", "_") + ".en.txt"))
    print(f"{name}: end_punct={[l.end_punct for l in L]} (want [',', '.', '!'])")
