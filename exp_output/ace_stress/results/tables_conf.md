Word filter: **conf**

### Text path (text2music, LM on; 5 seeds per variant, 15 for plain, acute, caps, lengthen, latin_acute, latin_plain: 18 measurable words per take)

Rates are over the measured polysyllabic words (see the filter line). *inner* = not the line's last word; *final* = the line's last word, where ACE stretches the last syllable regardless of stress. 90 % interval: take-level bootstrap. Chance for 2-syllable words is 0.5.

| lang | variant | measured / all | correct, all | correct, inner [90 % CI] | correct, final | traps (inner) | AAS line cov |
|---|---|---|---|---|---|---|---|
| ru | plain | 203/270 | 0.62 | 0.57 [0.51, 0.62] (n=143) | 0.75 (n=60) | 0.59 (n=69) | 0.84 |
| ru | plain_e | 71/90 | 0.49 | 0.46 [0.34, 0.57] (n=48) | 0.57 (n=23) | 0.55 (n=22) | 0.90 |
| ru | acute | 202/270 | 0.65 | 0.61 [0.55, 0.67] (n=138) | 0.73 (n=64) | 0.70 (n=69) | 0.73 |
| ru | caps | 137/270 | 0.50 | 0.52 [0.43, 0.60] (n=95) | 0.45 (n=42) | 0.59 (n=46) | 0.64 |
| ru | plus | 54/90 | 0.50 | 0.47 [0.27, 0.69] (n=38) | 0.56 (n=16) | 0.50 (n=18) | 0.68 |
| ru | lengthen | 143/270 | 0.67 | 0.68 [0.63, 0.73] (n=97) | 0.65 (n=46) | 0.70 (n=46) | 0.67 |
| ru | hyphen | 47/90 | 0.43 | 0.34 [0.22, 0.50] (n=32) | 0.60 (n=15) | 0.62 (n=16) | 0.67 |
| ru | respell | 66/90 | 0.52 | 0.48 [0.38, 0.59] (n=46) | 0.60 (n=20) | 0.52 (n=23) | 0.83 |
| ru | latin_acute | 144/270 | 0.66 | 0.65 [0.57, 0.73] (n=98) | 0.67 (n=46) | 0.69 (n=45) | 0.59 |
| ru | latin_plain | 166/270 | 0.54 | 0.54 [0.47, 0.62] (n=112) | 0.54 (n=54) | 0.58 (n=55) | 0.80 |
| en | plain | 9/35 | 0.44 | 0.44 [0.20, 1.00] (n=9) | - (n=0) | 0.44 (n=9) | 0.69 |
| en | acute | 20/35 | 0.55 | 0.55 [0.20, 0.83] (n=20) | - (n=0) | 0.55 (n=20) | 0.78 |
| en | caps | 9/35 | 0.56 | 0.56 [0.00, 0.75] (n=9) | - (n=0) | 0.56 (n=9) | 0.63 |
| en | plus | 6/35 | 0.33 | 0.33 [0.00, 0.40] (n=6) | - (n=0) | 0.33 (n=6) | 0.31 |
| en | lengthen | 13/35 | 0.54 | 0.54 [0.40, 0.67] (n=13) | - (n=0) | 0.54 (n=13) | 0.58 |
| en | hyphen | 3/35 | 0.33 | 0.33 [0.00, 1.00] (n=3) | - (n=0) | 0.33 (n=3) | 0.48 |

### Melody path (cover mode, our node, strength 1.0 unless cs0.5, timbre none; text as in the text column; 6 or 12 seeds per cell, 18 measurable words per take)

*follows guide* = the prominent syllable is the one the guide put on the long, high note (the lexical stress in the right guide, the moved one in the wrong guide). *lexically correct* = prominent syllable is the real stress. Words of the guide whose long note is the lexical stress in both guides (none here) are not double counted.

| lang | guide | text | measured / all | follows guide [90 % CI] | lexically correct | inner words: follows guide |
|---|---|---|---|---|---|---|
| en | right | acute | 12/48 | 0.58 [0.40, 0.80] | 0.58 | 0.58 (n=12) |
| en | right | plain | 9/48 | 0.56 [0.17, 0.83] | 0.56 | 0.56 (n=9) |
| en | wrong | acute | 12/48 | 0.42 [0.38, 0.50] | 0.50 | 0.42 (n=12) |
| en | wrong | plain | 10/48 | 0.30 [0.10, 0.57] | 0.70 | 0.30 (n=10) |
| ru | right | acute | 129/216 | 0.74 [0.65, 0.82] | 0.74 | 0.77 (n=95) |
| ru | right | hyphen | 41/108 | 0.68 [0.57, 0.85] | 0.68 | 0.62 (n=26) |
| ru | right cs0.5 | plain | 9/108 | 0.44 [0.20, 1.00] | 0.44 | 0.67 (n=6) |
| ru | right | plain | 101/216 | 0.59 [0.52, 0.67] | 0.59 | 0.54 (n=72) |
| ru | wrong | acute | 40/108 | 0.50 [0.42, 0.58] | 0.40 | 0.59 (n=27) |
| ru | wrong cs0.5 | plain | 6/108 | 0.67 [0.00, 0.80] | 0.33 | 0.75 (n=4) |
| ru | wrong | plain | 31/108 | 0.61 [0.49, 0.74] | 0.35 | 0.59 (n=22) |
