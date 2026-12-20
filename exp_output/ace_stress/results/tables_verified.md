Word filter: **verified**

### Text path (text2music, LM on; 5 seeds per variant, 15 for plain, acute, caps, lengthen, latin_acute, latin_plain: 18 measurable words per take)

Rates are over the measured polysyllabic words (see the filter line). *inner* = not the line's last word; *final* = the line's last word, where ACE stretches the last syllable regardless of stress. 90 % interval: take-level bootstrap. Chance for 2-syllable words is 0.5.

| lang | variant | measured / all | correct, all | correct, inner [90 % CI] | correct, final | traps (inner) | AAS line cov |
|---|---|---|---|---|---|---|---|
| ru | plain | 184/270 | 0.60 | 0.53 [0.48, 0.60] (n=129) | 0.76 (n=55) | 0.57 (n=61) | 0.84 |
| ru | plain_e | 65/90 | 0.51 | 0.47 [0.33, 0.60] (n=47) | 0.61 (n=18) | 0.52 (n=21) | 0.90 |
| ru | acute | 184/270 | 0.61 | 0.56 [0.52, 0.61] (n=124) | 0.72 (n=60) | 0.63 (n=57) | 0.73 |
| ru | caps | 104/270 | 0.54 | 0.53 [0.42, 0.62] (n=80) | 0.58 (n=24) | 0.59 (n=32) | 0.64 |
| ru | plus | 32/90 | 0.44 | 0.39 [0.29, 0.50] (n=23) | 0.56 (n=9) | 0.50 (n=10) | 0.68 |
| ru | lengthen | 123/270 | 0.67 | 0.70 [0.63, 0.76] (n=82) | 0.63 (n=41) | 0.71 (n=35) | 0.67 |
| ru | hyphen | 35/90 | 0.37 | 0.25 [0.06, 0.48] (n=24) | 0.64 (n=11) | 0.50 (n=10) | 0.67 |
| ru | respell | 61/90 | 0.57 | 0.52 [0.41, 0.64] (n=42) | 0.68 (n=19) | 0.61 (n=18) | 0.83 |
| ru | latin_acute | 101/270 | 0.65 | 0.65 [0.55, 0.73] (n=69) | 0.66 (n=32) | 0.77 (n=31) | 0.59 |
| ru | latin_plain | 63/270 | 0.52 | 0.55 [0.45, 0.66] (n=44) | 0.47 (n=19) | 0.65 (n=20) | 0.80 |
| en | plain | 4/35 | 0.25 | 0.25 [0.00, 1.00] (n=4) | - (n=0) | 0.25 (n=4) | 0.69 |
| en | acute | 1/35 | 0.00 | 0.00 [0.00, 0.00] (n=1) | - (n=0) | 0.00 (n=1) | 0.78 |
| en | caps | 2/35 | 0.00 | 0.00 [0.00, 0.00] (n=2) | - (n=0) | 0.00 (n=2) | 0.63 |
| en | plus | 1/35 | 0.00 | 0.00 [0.00, 0.00] (n=1) | - (n=0) | 0.00 (n=1) | 0.31 |
| en | lengthen | 1/35 | 0.00 | 0.00 [0.00, 0.00] (n=1) | - (n=0) | 0.00 (n=1) | 0.58 |
| en | hyphen | 1/35 | 0.00 | 0.00 [0.00, 0.00] (n=1) | - (n=0) | 0.00 (n=1) | 0.48 |

### Melody path (cover mode, our node, strength 1.0 unless cs0.5, timbre none; text as in the text column; 6 or 12 seeds per cell, 18 measurable words per take)

*follows guide* = the prominent syllable is the one the guide put on the long, high note (the lexical stress in the right guide, the moved one in the wrong guide). *lexically correct* = prominent syllable is the real stress. Words of the guide whose long note is the lexical stress in both guides (none here) are not double counted.

| lang | guide | text | measured / all | follows guide [90 % CI] | lexically correct | inner words: follows guide |
|---|---|---|---|---|---|---|
| en | right | acute | 0/48 | - | - | - |
| en | right | plain | 2/48 | 0.50 [0.00, 1.00] | 0.50 | 0.50 (n=2) |
| en | wrong | acute | 2/48 | 0.50 [0.50, 0.50] | 0.50 | 0.50 (n=2) |
| en | wrong | plain | 4/48 | 0.50 [0.33, 1.00] | 0.50 | 0.50 (n=4) |
| ru | right | acute | 105/216 | 0.73 [0.64, 0.83] | 0.73 | 0.75 (n=67) |
| ru | right | hyphen | 28/108 | 0.68 [0.55, 0.88] | 0.68 | 0.57 (n=14) |
| ru | right cs0.5 | plain | 6/108 | 0.33 [0.00, 1.00] | 0.33 | 0.50 (n=4) |
| ru | right | plain | 61/216 | 0.51 [0.45, 0.58] | 0.51 | 0.40 (n=35) |
| ru | wrong | acute | 25/108 | 0.44 [0.36, 0.52] | 0.40 | 0.62 (n=16) |
| ru | wrong cs0.5 | plain | 4/108 | 0.75 [0.00, 1.00] | 0.25 | 1.00 (n=3) |
| ru | wrong | plain | 11/108 | 0.45 [0.23, 0.75] | 0.55 | 0.50 (n=8) |
