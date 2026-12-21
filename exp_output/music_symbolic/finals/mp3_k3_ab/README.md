# mp3_k3_ab: K=3 vs K=2 ACE covers, blind A/B (2026-12-21)

Production cover cell (cs 1.0, capA_dry, Awata guides with pitch model: RU pexp60fixvib, EN pexp100vib), noised start at step 2 (K=2, current production) vs step 3 (K=3). Songs v3b_ru_c1f and v3b_en_r1f.
8 trials (4 RU, 4 EN), same seed and same 40 s on both sides, -18 LUFS, 320 kbps. Fill `answers.md`; the key is in `exp_output/ace_k3_production/results/listen_key.md` (do not open it before answering). Score: `python3 exp_output/ace_k3_production/scripts/score_listening.py`.
Why: the measures favour K=3 on notes and words, the pre-registered rule kept K=2 on narrow single-seed failures, and K=3's accompaniment is measurably closer to the guide's synthetic backing. Details: `docs/research/2026-12-21-ace-k3-production.md`. Audio is git-ignored.
