| arm | recall per seed | median | Whisper | skipped | kappa | dropouts per seed |
|---|---|---|---|---|---|---|
| b3f | 0.88 0.90 0.91 0.84 0.89 0.90 0.91 0.90 | 0.900 | 0.893 | 0 0 0 0 0 0 0 0 | 0.445 | 2 0 1 0 2 0 2 1 |
| b3fh | 0.89 0.88 0.88 0.89 0.89 0.91 0.82 0.89 | 0.887 | 0.900 | 0 0 0 0 0 0 0 0 | 0.468 | 3 0 2 0 2 0 2 2 |
| b3ph | 0.81 0.85 0.91 0.82 0.85 0.88 0.86 0.88 | 0.857 | 0.881 | 0 0 0 0 0 0 0 0 | 0.497 | 3 0 1 1 2 0 4 1 |

b3fh - b3f: median -0.007, better/worse 3/4, sign-flip p 0.453

b3ph - b3f: median -0.031, better/worse 0/7, sign-flip p 0.016

b3ph - b3fh: median -0.031, better/worse 2/6, sign-flip p 0.227
