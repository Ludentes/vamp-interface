# Listening pack: final Umka songs on the new lyrics (2026-12-21)

14 files, `L01.wav` ... `L14.wav`, in a shuffled order. They cover both lyric versions (main and alternative), in
English and Russian, plus two reference files that calibrate the scale. The key is in `../_keys/` (git-ignored).
Don't open it before rating.

1. Use the rules in `exp_output/music_eval/listening_protocol.md`: headphones, one volume setting, one listen per
   file top to bottom, then fill its row in `ratings.csv`.
2. **`melody`:** the column asks "does it sing our tune?". Before rating it, play the matching tune from
   `guides/` once. The four songs are:
   - `v3_*`: main English;
   - `v3_ru_*`: main Russian;
   - `v3b_en_*`: alternative English;
   - `v3b_ru_*`: alternative Russian.
   The `guides/` files are the plain sung tune with a simple piano. Leave `melody` empty if you can't tell which
   song a file is.
3. The lyrics are in `data/song_spec/lyrics/umka.v3.{en,ru}.txt` and `umka.v3b.{en,ru}.txt`. Rate `words` before
   reading them.
