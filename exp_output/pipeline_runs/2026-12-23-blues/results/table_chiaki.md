| arm | recall per seed | median | Whisper | skipped | kappa | dropouts per seed |
|---|---|---|---|---|---|---|
| b3L | 0.94 0.85 0.86 0.86 0.89 0.91 0.86 0.88 | 0.869 | 0.900 | 0 0 0 0 0 0 0 0 | 0.479 | 5 0 2 0 2 0 2 1 |
| b3chA | 0.88 0.90 0.90 0.86 0.85 0.91 0.90 0.91 | 0.900 | 0.893 | 0 0 0 0 0 0 0 0 | 0.304 | 1 0 1 1 0 2 2 1 |
| b3chB | 0.90 0.84 0.89 0.88 0.89 0.90 0.89 0.86 | 0.887 | 0.869 | 0 0 0 0 0 0 0 0 | 0.305 | 1 0 1 0 0 0 2 1 |

b3chA - b3L: median +0.019, better/worse 4/2, sign-flip p 0.656

b3chB - b3L: median -0.006, better/worse 3/4, sign-flip p 0.875

b3chB - b3chA: median -0.013, better/worse 3/5, sign-flip p 0.477
