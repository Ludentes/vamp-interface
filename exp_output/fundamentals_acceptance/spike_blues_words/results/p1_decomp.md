
(file p1_blues.json)

### blues

| run | harness (GigaAM, exact, whole song) | windowed exact (sum per line) | windowed exact, windows concatenated | windowed fuzzy | exact-vs-fuzzy gap | harness-vs-windowed-exact gap |
|---|---|---|---|---|---|---|
| guide | 0.554 | 0.571 | 0.571 | 0.732 | +0.161 | +0.017 |
| bl_s1 | 0.393 | 0.375 | 0.375 | 0.500 | +0.125 | -0.018 |
| bl_s2 | 0.482 | 0.518 | 0.536 | 0.571 | +0.054 | +0.036 |
| bl_s3 | 0.464 | 0.536 | 0.536 | 0.679 | +0.143 | +0.072 |
| bl_s4 | 0.357 | 0.357 | 0.375 | 0.464 | +0.107 | +0.000 |
| bl_s5 | 0.518 | 0.554 | 0.589 | 0.643 | +0.089 | +0.036 |
| bl_s6 | 0.554 | 0.643 | 0.643 | 0.714 | +0.071 | +0.089 |
| bl_s7 | 0.554 | 0.607 | 0.607 | 0.839 | +0.232 | +0.053 |
| bl_s8 | 0.500 | 0.554 | 0.554 | 0.732 | +0.179 | +0.054 |

medians over covers: windowed exact 0.545, fuzzy 0.661

(file p1_jazz.json)

### jazz

| run | harness (GigaAM, exact, whole song) | windowed exact (sum per line) | windowed exact, windows concatenated | windowed fuzzy | exact-vs-fuzzy gap | harness-vs-windowed-exact gap |
|---|---|---|---|---|---|---|
| guide | 0.750 | 0.636 | 0.636 | 0.750 | +0.114 | -0.114 |
| jz_s1 | 0.795 | 0.682 | 0.705 | 0.773 | +0.091 | -0.113 |
| jz_s2 | 0.773 | 0.568 | 0.591 | 0.705 | +0.136 | -0.205 |
| jz_s3 | 0.818 | 0.795 | 0.818 | 0.909 | +0.114 | -0.023 |
| jz_s4 | 0.818 | 0.636 | 0.659 | 0.727 | +0.091 | -0.182 |
| jz_s5 | 0.841 | 0.818 | 0.841 | 0.886 | +0.068 | -0.023 |
| jz_s6 | 0.818 | 0.773 | 0.795 | 0.841 | +0.068 | -0.045 |
| jz_s7 | 0.773 | 0.659 | 0.682 | 0.795 | +0.136 | -0.114 |
| jz_s8 | 0.705 | 0.659 | 0.682 | 0.864 | +0.205 | -0.046 |

medians over covers: windowed exact 0.670, fuzzy 0.818

(file p1_jazzw.json)

### jazz

| run | harness (GigaAM, exact, whole song) | windowed exact (sum per line) | windowed exact, windows concatenated | windowed fuzzy | exact-vs-fuzzy gap | harness-vs-windowed-exact gap |
|---|---|---|---|---|---|---|
| guide | 0.750 | 0.614 | 0.682 | 0.705 | +0.091 | -0.136 |
| jz_s1 | 0.795 | 0.773 | 0.818 | 0.795 | +0.023 | -0.022 |
| jz_s2 | 0.773 | 0.614 | 0.636 | 0.705 | +0.091 | -0.159 |
| jz_s3 | 0.818 | 0.795 | 0.841 | 0.909 | +0.114 | -0.023 |
| jz_s4 | 0.818 | 0.659 | 0.727 | 0.818 | +0.159 | -0.159 |
| jz_s5 | 0.841 | 0.750 | 0.773 | 0.841 | +0.091 | -0.091 |
| jz_s6 | 0.818 | 0.773 | 0.795 | 0.818 | +0.045 | -0.045 |
| jz_s7 | 0.773 | 0.727 | 0.773 | 0.841 | +0.114 | -0.046 |
| jz_s8 | 0.705 | 0.568 | 0.591 | 0.795 | +0.227 | -0.137 |

medians over covers: windowed exact 0.739, fuzzy 0.818
