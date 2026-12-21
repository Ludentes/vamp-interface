# Candidate notes per code frame under a digit mask (RU main song, 706 sung 200 ms frames, score MIDI 55-69, candidate window 55-72)

| scale source | digits | median set size | frames with >= 3 notes | frames with a +-1 neighbour | frames with the octave (+-12) |
|---|---|---|---|---|---|
| sine | d0+d2 | 1 | 0.00 | 0.00 | 0.00 |
| sine | all 6 | 1 | 0.00 | 0.00 | 0.00 |
| saw | d0+d2 | 3 | 0.58 | 0.39 | 0.08 |
| saw | all 6 | 1 | 0.00 | 0.00 | 0.00 |
| vowel | d0+d2 | 4 | 0.77 | 0.58 | 0.50 |
| vowel | all 6 | 1 | 0.00 | 0.00 | 0.00 |

Prediction (review): median set >= 3 or a +-1 neighbour in most frames -> a d0+d2 mask cannot pin the melody.
