---
status: live
topic: music-generation
---

# The playground sings with CHiAKi, and has a credits page (2026-12-25)

Kirill: "Yes, start with the CHiAKi voice and credits page". First two items of "before colleagues can use it".

## Done

- **Sung stems:** all three sung versions of both songs (original, stresses on beats, open endings) are now CHiAKi plain, pitch expression 60 with
  our vibrato: the settings of the accepted guides. Four builds were new; the originals already existed.
- **English words:** the playground moved from v2 to v3b, the words Kirill approved on 2026-12-24. Step texts and one lesson quote follow.
- **Finished recordings:** Russian `chiA_s6` (word recall 0.97, the best of 8, both recognisers hear «Умка»; it was one of the takes in the CHiAKi listening set).
  English `en_v3b_s2` (the take Kirill called good). No sound made by or from Awata is left in the two songs. `test-jazz`, the tests' own song, still uses Awata; a built site does not carry it.
- **Credits page** (`#/credits`, linked at the foot of every page, both languages): voice, guide voice, ACE-Step, piano, fonts, a note that the songs are
  made with AI. `licences.txt` holds the licence texts of the libraries; `pnpm licences` rewrites it, a test fails when it is out of date.

## Open: the words are less clear in the voice alone

Words heard, bench cutting, one rendering each (`exp_output/pipeline_runs/2026-12-25-playground-voice/words.txt`):

| Voice alone | Awata, GigaAM / Whisper | CHiAKi, GigaAM / Whisper |
|---|---|---|
| Russian, original | 0.90 / 0.90 | 0.66 / 0.69 |
| Russian, stresses on beats | 0.87 / 0.88 | 0.67 / 0.79 |
| Russian, open endings | 0.88 / 0.90 | 0.73 / 0.82 |
| English, original (other words) | - / 0.84 | - / 0.71 |
| English, stresses on beats | - / 0.82 | - / 0.73 |
| English, open endings | - / 0.63 | - / 0.74 |

English compares different words, and its open-ending Awata figure dropped a whole opening, so read English as a hint only. The lessons show each syllable
in the score, and the finished recordings are not affected in this way. The recogniser is not a listener: Kirill's ear decides.
The weakest Russian place in all three versions is «начнёт рассказ портрет … связь оборвётся, бывает».

If it is not clear enough: rewrite nothing first; try consonant length and strength in the voice program, then the lessons' voice volume.

Listening: `exp_output/fundamentals_acceptance/listen_2026-12-25_playground_voice/`.

## Found on the way

OpenUtau's command-line harness crashed in two of four builds run at once, while loading the project; one at a time they passed. Run voice builds one at a time.
The crash lies after the raw render: `build_voice.sh NAME ... NAME` (its own name as base) resumes from there.
