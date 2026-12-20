---
status: live
topic: music-generation
---

# Final Umka songs on the new lyrics: manual verification guide

These checks cover the 2026-12-21 build of the four songs: the main and alternative lyrics, each in EN and RU. The
decisions and numbers behind it are in `exp_output/final_v3/report.md`.

Run everything from the repo root `~/w/vamp-interface`. The audio is in git-ignored folders on this PC.

## Listen blind first (about 45 minutes)

1. Open the rating sheet `exp_output/song_spec/listening/final-v3-2026-12-21/ratings.csv` and the rules
   `exp_output/music_eval/listening_protocol.md`.
2. Put headphones on, set the volume once on `L01`, and leave it there.
3. Play `L01.wav` to `L14.wav` in order, once each, from top to bottom:
   ```
   cd exp_output/song_spec/listening/final-v3-2026-12-21 && for f in L*.wav; do echo $f; ffplay -nodisp -autoexit -loglevel quiet $f; done
   ```
   After each file, fill its row.
4. **`melody`:** rate this column only after you have played the guide for that song once (`guides/*.wav`):
   - `v3_en_*`: main English;
   - `v3_ru_*`: main Russian;
   - `v3b_en_*`: alternative English;
   - `v3b_ru_*`: alternative Russian.
5. **`words`:** rate this column before reading the lyrics (`data/song_spec/lyrics/umka.v3*.{en,ru}.txt`).
6. When the sheet is full, open the key `exp_output/song_spec/listening/_keys/final-v3-2026-12-21.json`.

   Expected:
   - `L04` (the reverberant reference) gets the worst `echo`;
   - `L11` (the earlier ACE reference) gets a poor `opening` and poor `pauses` (first vocal after about 40 s, and a
     26 s gap).

   If not, the scale was used differently than in earlier rounds. Note it.

## Happy path: the picks

1. Play the four "expected best" files:
   ```
   F=exp_output/music_symbolic/finals
   ffplay -nodisp -autoexit $F/umka_v3_en_cover.flac
   ffplay -nodisp -autoexit $F/umka_v3_ru_drums.flac
   ffplay -nodisp -autoexit $F/umka_v3b_en_cover.flac
   ffplay -nodisp -autoexit $F/umka_v3b_ru_plain.flac
   ```
2. For each one, check:
   - Does the first verse start within about 15 s?
   - Is there any silence longer than a few seconds, especially around 1:15–1:30?
   - Is the word «Умка» / "Umka" stressed on the first syllable?
   - Is there echo near the end (RU)?
   - Does the voice sound metallic?
3. For the two EN covers, play the guide, then the cover. You should hear the same tune.
   ```
   ffplay -nodisp -autoexit exp_output/final_v3/guides/v3_en_c1f_t67_guide.flac
   ffplay -nodisp -autoexit exp_output/final_v3/guides/v3b_en_r1f_guide.flac
   ```

## Edge cases

- **Hook lines.** In the alternative song, listen for the 1-bar hook lines («Я здесь» / "I'm here"). Check
  whether they are sung or swallowed. The harness flagged 2–7 skipped lines in some alternative takes.
- **Russian stress.** In `umka_v3_ru_*` and `umka_v3b_ru_*`, check these words: уже, темно, касанье, звонок. The
  guide forced their stress, but the ACE takes may move it.
- **Voice height.** All picks sing at about F#4–G4. Only `umka_v3b_en_cover` sits at E4. Note whether either
  height feels too high.
- **Drums.** `umka_v3_ru_drums.flac` is the only take with drums. Say whether drums are wanted at all.

## Round trip: rebuild and re-measure one take

1. Start ComfyUI with ACE-Step under a memory cap, on port 8199:
   ```
   cd /home/newub/w/ComfyUI && systemd-run --user --unit=ace-final-v3 -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI \
     .venv/bin/python main.py --listen 127.0.0.1 --port 8199 --cache-none \
     --output-directory /home/newub/w/vamp-interface/exp_output/final_v3/audio --disable-auto-launch; cd -
   ```
2. Re-render the main EN cover pick:
   ```
   python3 exp_output/final_v3/scripts/run_ace.py cover --song v3_en --guide exp_output/final_v3/guides/v3_en_c1f_t67.json --strength 0.85 --caption capA_dry --seeds 2
   ```
   With the same settings and seed it returns at once. To get a fresh take, delete
   `exp_output/final_v3/takes/<tag>.json` first.
3. Measure it:
   ```
   python3 exp_output/final_v3/scripts/score_takes.py 'v3_en_cover_capA_dry_g-v3_en_c1f_t67_cs0.85_t-none_s2'
   python3 exp_output/final_v3/scripts/tables.py --takes | grep v3_en_cover | head -3
   ```
   Expected: recall about 0.86, kappa about 0.68, longest gap about 2 s, ringing about 9.5 dB.
4. Rebuild a guide from the draft (about 4 min, CPU):
   ```
   TESS=67 exp_output/final_v3/scripts/build_guide.sh v3 v3_en_c1f
   ```
   Expected output: a line with `"vocal_median": 67.0`, `"keyscale": "Ab major"`.
5. Stop ComfyUI when done:
   ```
   systemctl --user stop ace-final-v3
   ```

## Tests

```
uv run --no-project --with pytest --with pronouncing --with librosa python -I -m pytest tests/music_spec -q
```
Expected: all pass (128 passed, 3 skipped at the time of writing).
