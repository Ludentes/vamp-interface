# ace_ru_cover: making the ACE cover keep our melody in Russian

Append-only log.

- **2026-12-20 setup.** Read final_v3 report/progress/findings_r2, run_ace.py, ace_common.py, the cover node
  (cover_core.py), ComfyUI's ACE 1.5 text encoder, upstream ACE-Step-1.5 @ 2e59c9d task types. Noted: upstream has a
  `cover-nofsq` task (source = raw VAE latents of the guide, no FSQ round trip); ComfyUI's text-encoder instruction is
  the LM one ("Generate audio semantic tokens ..."), which upstream also uses as the cover instruction.
- **H0 (measurement validity).** Harness v1.4 on the guides themselves vs their breath-free score MIDI
  (`results/h0/`): RU guides kappa 0.735 (v3_ru_s1) and 0.762 (v3b_ru_c1f), recall 0.78 / 0.89, 0 skipped lines; EN
  guides kappa 0.83-0.85. The harness can see our melody in a Russian vocal, and GigaAM understands the Awata RU
  vocal well. So the low RU cover kappa is not a measurement artefact of Russian per se.
- **Setup.** Own ComfyUI on :8211 (`systemd-run --user --scope -p MemoryMax=32G`, `--cache-none`, output to
  `audio/`). Scripts: `make_guides.py` (guide variants: orig crop / synthetic "la" vocalise / flute / sine lead on the
  same steady accompaniment, first-N-lines excerpt + lyric excerpt), `run_cover.py` (driver, same workflow as
  final_v3 run_ace cover mode), `score.py` (harness batch), `summ.py` (table), `sweep_h1.sh`.
- **Interrupted by accident during the H1 sweep; resumed (2026-12-20).** Coordinator added: a piano player liked RU
  files "1 and 6" (probably umka_v3_ru_cover and umka_v3b_ru_runner_up, mapping unconfirmed): check whether these
  covers follow the tune more than kappa says.
- **Listener check (corrected mapping: liked = umka_v3b_ru_cover and umka_v3_ru_plain).** `probes/line_melody.py`
  (harness f0 + per-line pitch.melody, PNGs in `plots/listener/`, numbers in `plots/listener/line_melody.json`):
  - umka_v3b_ru_cover keeps much of our tune: whole kappa 0.47 vs the breath-free score (EN cover reference 0.69,
    plain floor 0.07, guide ceiling 0.77), onset F1 0.77 (EN ref 0.79), pitch acc 0.59, per-line kappa >= 0.5 on
    12/24 lines. Verses and choruses follow the score note for note except the lowest notes (G3/C4), which ACE
    replaces with its own higher notes (F#4-G4). The bridge (lines 17-20) is not our tune (per-line kappa ~0).
  - Its 7 "skipped" lines: 4 are real (bridge lines 17-20: neither GigaAM nor Whisper finds any of their words; the
    f0 shows a few held notes, not syllabic singing). 3 are hook lines «Умка, я здесь» (5, 13, 21) that GigaAM misses
    and Whisper hears (5, 21 full; 13 at 0.67). So 4 real skips, 3 ASR misses.
  - umka_v3_ru_plain is ACE's own tune (kappa 0.01 vs our score): the listener liked one cover and one plain take.
  - umka_v3_ru_cover (main song) follows the choruses closely but in the verses and bridge, where the score drops to
    A3-C4, it sings its own line at G4-Ab4. Hypothesis (new, H5): the RU-vs-EN gap is mostly register, not language:
    the EN picks used the G4 (t67) guide; on E4 guides EN kappa was also low (0.31). Testing with
    `probes/note_register.py` (hit rate per score pitch, final_v3 covers, E4 vs G4 guides, EN vs RU).
- **H1 sweep** (main song, 8 lines, 4 seeds, cs 1.0, capA_dry, acute): all 28 takes made; scoring.
- **H1 screen result** (`results/harness/`, `python3 scripts/cells.py results/harness`), excerpt = first 8 lines,
  medians of 4 seeds: RU Awata guide kappa 0.455 / recall 0.76; EN control (EN guide + EN lyrics) 0.474 / 0.87;
  EN guide audio + RU lyrics 0.364 / 0.77; flute 0.168 / 0.37 (4-6 skipped); "la" vocalise -0.05 / 0.44 (4 skipped);
  sine 0.657 / recall 0.00 (ACE copies the sine as an instrument line and sings nothing); no guide (cs 0) 0.085.
  **H1 rejected:** a word-free guide removes the words (ACE takes the syllable plan from the guide codes), and on
  the excerpt the RU guide holds the tune as well as EN does. Phonetic conflict is not the cause.
- **H5 register probe** (`probes/note_register.py`, `results/note_register.json`; hit rate = share of a score
  note's frames sung within 50 c, by score pitch, final_v3 covers at cs 1.0): on the same E4 guide, EN sings the low
  notes at pitch (A3 57 -> sung 57.1, C4 60 -> 60.1, hit 0.50) while RU lifts them (57 -> 69.1, 58 -> 69.9, i.e. an
  octave up; 60 -> 66.0), hit 0.09-0.15. The alt song RU lifts G3 55 -> 67 (octave). High notes (65-69) are kept in
  both languages (0.52-0.90). So ACE's Russian voice has a higher floor (about E4) than its English voice, and every
  note below it is re-pitched. That is most of the RU-vs-EN kappa gap. On the G4 guide RU keeps the high notes, but
  hits only 0.24-0.36 on 60-65 and loses lines (final_v3: recall 0.47).
- **Rounds 2-3 on the excerpt** (same 8 lines, 4 seeds, medians): every E4 cell sits at kappa 0.37-0.47 and recall
  0.73-0.83: lyric form plain 0.42 / acute 0.455 / lengthen 0.46 (**H2: no effect beyond seed noise**); RU-singing
  timbre reference (separated vocal of umka_v3_ru_plain) 0.47 (**H3: no effect**); low-voice caption 0.41; ACE
  language tag "en" with the RU text 0.42 (recall 0.83, the best). G4 guides: RU 0.35-0.41 and EN 0.465, both with
  skipped opening lines (recall 0.51-0.64). The register probe on the excerpt (`results/note_register_excerpt.json`)
  shows RU singing the low notes at pitch more often than in the full songs (sung medians 57.1/58.0/60.1, hit
  0.18-0.42 vs EN 0.46-0.65). **The 69 s excerpt does not reproduce the full-song RU failure**, so screening moved
  to the full songs (`sweep_full1.sh`: baseline / ACE language "en" / low caption, both songs;
  `sweep_full2.sh`: start from the noised guide latent at step K = 1, 2, 3 of 8, upstream cover_noise_strength,
  via KSamplerAdvanced; `run_cover.py --noise-start`).
- **Full songs, round 1** (main song, 4 seeds): baseline kappa 0.22 / recall 0.76 (matches final_v3); ACE language
  "en" 0.21; low caption 0.20. Alt song: baseline 0.42 / 0.72 with 4 skipped lines in every take; "en" 0.40.
  Neither caption nor language tag moves the full-song result.
- **Full songs, noised-guide start (upstream cover_noise_strength)** — main song, 4 seeds, E4 guide, cs 1.0, acute:
  K=1 kappa 0.59 / recall 0.83 / 0 skipped; **K=2 0.76 / 0.855 / 0 skipped**; K=3 0.83 / 0.86 (ringing 12.6, over the
  gate). Longest gap 0.9-1.2 s (baseline 5.9), SongEval mean 4.19-4.24 (baseline 4.04), Audiobox PQ unchanged (8.15
  vs 8.20). First success of the spike.
- **Copy check** (`probes/guide_leak.py`, `results/guide_leak_v3.json`): similarity of take to guide rises with K
  (log-mel mix 0.78 baseline -> 0.82 / 0.845 / 0.87 for K=1/2/3; self = 1.0; the plain ACE pick = 0.65), and the
  separated vocals' MFCC timbre distance to the Awata vocal stays where the baseline is (34-44 vs 30-40), so the
  voice is not the Awata voice. Not a copy by these proxies; listening must confirm (accompaniment similarity rises
  0.80 -> 0.86-0.88: the synthetic arpeggio may be leaking into the piano).
- **Confirmation sweep** `sweep_full3.sh`: K = 1, 2 on both songs, 8 seeds each; scoring.
- **Confirmation (8 seeds) and piano guide.** Main song K=2: kappa 0.775 (0.74-0.86), recall 0.83, GigaAM skipped
  lines 0 in 7/8 takes. Alt song K=2: kappa 0.79 (0.71-0.85), recall 0.77, but GigaAM finds no words in the bridge
  (lines 17-20) in 9 of 11 takes. Piano-accompaniment guides (`render_guides.py --acc build`, breath-free, main
  song now 1-bar intro): main K=2 kappa 0.835 / recall 0.80 / ringing 10.9, first vocal 3.9 s; alt 0.83 / 0.735.
- **The alt bridge** (`plots/ns2/`): with K=2 the bridge IS sung on our melody (per-line kappa 0.49-0.93, voiced
  0.8-1.0) and the vocal detector covers it, but GigaAM returns no words for those clips; so it is sung without
  recognisable words in most seeds (in final_v3 the bridge was neither our tune nor words). Takes with all 24 lines:
  alt K=2 seed 2 (steady guide) and seed 4 (piano guide).
- **Register with K=2** (`results/note_register_ns.json`, main song, 4 seeds each): low notes now sung at pitch:
  A3 hit 0.75 (baseline 0.06, sung at 69), Bb3 0.80 (0.07), C4 0.63 (0.14), D4 0.86 (0.11). The noised start
  removes the register lift.
- **Alt follow-up** `sweep_full5.sh`: piano guide seeds 5-8; plain lyrics (no accents) seeds 1-8; scoring.
- **Second listener: "word endings swallowed" in umka_v3b_ru_cover and umka_v3b_ru_runner_up** (`probes/endings.py`,
  `results/endings_score.txt`, `results/endings_text.txt`). Score side: the v3b_ru_c1f rhythm does not shorten
  line ends: line-final notes 1.5-2 quarters (0/24 at or below 1 q), and every line is followed by an eighth rest
  (0.5 q, 0.45 s; v3 main has 0.25-0.5 q) before the next line, the same as the EN alt draft. Text side (GigaAM
  transcript aligned to the lyric): the lost endings in the v3b covers are the final "-т" of the line-final verbs
  (молчит -> молчи, прилетит -> прилети, заговорит -> заговори), heard as the imperative forms, which are also real
  words. The plain v3b take loses the same endings (4 words), so it is ACE's diction on a final consonant after a
  held vowel, not the cover method. K=2 takes: the same words still lose "-т" in some seeds (steady guide s4, s8;
  piano guide s2, s4), others are clean (steady s1, s2, s3, s7; piano s1, s3). Main song K=2: line-final words
  0.92-1.0 exact; its lost endings are inner words (связь -> свя, каждый -> кажд).
- ComfyUI :8211 stopped (systemctl --user stop ace-ru-cover-comfy.scope). OOM'd harness take re-scored.
