# Checking the music-theory playground by hand

For someone who does not write code. You need headphones and Google Chrome. It takes about fifteen minutes.
Nothing here is on the internet: the page runs on this computer.

The guide gives the English button names. If your Chrome is set to Russian, the site opens in Russian by itself: press
**English** at the top right first, and check the Russian afterwards (see *Russian*).

## Starting it

Open a terminal and paste these lines:

```bash
cd ~/w/vamp-interface/playground
pnpm install
pnpm build
pnpm preview
```

The last line prints an address, usually `http://localhost:4173`. Open it in Chrome. Leave the terminal open; press
Ctrl+C there when you are done.

If the page opens but says a song could not be loaded, the audio has not been made on this computer. Making it needs
the sung builds and the finished recording, which are not in git: they are only on the computer where the song was made.
There, run this once, then start again:

```bash
cd ~/w/vamp-interface
.venv-music/bin/python -m playground.pipeline.make_song
```

## The main path

Do this for each of the two lessons.

1. The front page lists two questions: what a dominant chord does, and what syncopation is. Open one.
2. Before pressing anything: the version buttons show only letters. Nothing on the page tells you the answer.
3. Press **Play**. A short piece of the song repeats. Press **B** (and **C**) while it plays: the music carries on
   from the same place, without a restart, a click or a jump.
4. Pick an answer. No answer is marked right or wrong. A reply about your choice appears, then the names of the
   versions, the score, the explanation and the term. On a narrow screen **Read more** opens the rest of the
   explanation.
5. In the dominant lesson press **Show chord names**: names such as B7 and Am7 appear. Press **Hide chord names**.
6. Press **Play the whole song**, once while the loop is playing and once while paused: both times the song starts from
   the beginning. Then press the button that takes you back to the bars.
7. Under **Change it yourself**, press each button: the whole song plays from the start in that version.
8. Under **Try your ear**, choose another version first, then press the button: the song starts from the beginning in
   version A. **Show the answer** opens the answer and then hides it.
9. Follow the link to the song step by step.

On the song page:

- Each step shows a title, one line and, for most steps, a player. **Reasons and other options** opens what was
  chosen, why, and what else was possible. The words are for a reader who has not studied music: mark any term that is
  used before it is explained.
- Press play on a few steps (chords, rhythm, melody, band, voice, sung guide, finished recording). Only one thing sounds at a time.
- At the bottom, play the whole song and switch between the four versions.
- Type bar numbers under the score and press the loop button.

## What to listen for

**Dominant lesson.** The loop is the last line: «свет, экраны, всё без спешки — Умка будит весь музей». The versions
differ for under a second, under the word «будит». Follow the piano's low notes (there is no separate bass).

- A: just before the last chord the low note steps up by the smallest step there is.
- B: the low note comes up to home by a step twice as wide, and the chord under «будит» blends with the one before.
- C: the home chord is already there on «будит».
- Is the difference audible to you at all? If you need several tries, write that down: it matters more than anything
  else in this check. In particular, does B sound like the chord before «будит» simply held on?
- Last step, **Try your ear**: in A a pull lands on home eight times after the introduction. Can you catch a few by
  following the piano's low notes? Do not expect to count exactly eight: some other places sound like arrivals too, and
  the answer says which.

**Syncopation lesson.** The loop is the first eight bars: two bars of the band alone, then the first line and a half.
The score shows no chords here.

- A: the first «бросьте» starts after the tap, more than half-way to the next one; the second jumps in just before the
  next bar. The same happens with «хватит» and «в этой».
- B: all of these start with the beat.
- The piano and drums must not change when you switch.
- Last step, **Try your ear**: bars 19 to 26 have no shifted stresses. Can you tell?

**In both.** Note any bark, stretched vowel, wrong stress or dropout in the singing, with the word where you heard it.
Note if voice and band seem out of step with each other.

## The home note lesson

- Switch between A and B on the last word. In B the tune should sound unfinished, not wrong.
- The rest of the singing, and the loudness of the last word, should not change when you switch.

## Odd situations

| Do this | You should see |
|---|---|
| Press a version button while the song is still loading (from the same computer it loads too fast: first press F12, open Network and choose a slow connection) | The buttons are greyed out until loading ends |
| Play, switch to another browser tab for a minute, come back | Voice and band still together |
| Move the position slider while the loop is on | Playback stays inside the repeated bars |
| Press **Skip to the explanation** instead of answering | The explanation appears |
| Press Space, the keys 1, 2, 3, and the left and right arrows | Play and pause, choose a version, move by a bar |
| Start a step's player while the whole song plays | The whole song stops |
| Open an address that does not exist, such as `http://localhost:4173/#/lesson/nothing` | A message, not a blank page |
| Open **Volume** and turn down **Voice volume** or **Band volume** | Only that part gets quieter |

## Phone

The preview address works only on this computer. To imitate a phone: in Chrome press F12, then Ctrl+Shift+M, and set
the width to 360. To use a real phone on the same Wi-Fi, start with `pnpm preview --host` and open the "Network"
address it prints.

- Nothing scrolls sideways, on any page.
- The play and version buttons stay at the top while you scroll through the explanation and score.
- Every button is easy to hit with a thumb.
- On an iPhone, check that sound comes out with the silent switch off and on, and write down what happens.

## Russian

Press **Русский** at the top right and go through all three lessons and the song page again.

- Every sentence reads as written by a Russian speaker. Mark any that sounds translated.
- No English is left over.
- The song changes with the language: English pages play the English-sung song, Russian pages the Russian one. Switching
  stops the sound and keeps you on the same page.
- In the finished English recording, the name should be sung "OOM-ka" and the word "mu-SE-um". No check of ours can tell;
  only your ears can.
- Long words do not spill out of buttons.

## Known before you start

- On a narrow phone, two sung syllables can touch each other in the score.
- The voice is synthetic and is only a guide.
