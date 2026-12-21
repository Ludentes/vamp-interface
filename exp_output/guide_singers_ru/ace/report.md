# guide_singers_ru/ace: ACE covers from the Oktyabrina guides vs Awata

Oktyabrina_DS is a **private test only**: commercial use needs the author's permission; porting into another engine and
voice cloning are prohibited. Nothing here (takes, MP3s) may be published or used commercially until the author agrees.

## Outcome

- **K=3 beats K=2 for every guide** on note hits, recall, kappa and skipped lines (all three guides, 4 of 4 measures).
  The spike's A0-at-K=3 finding holds across singers; ringing stays under the 12 dB gate (9.8-11.3 dB medians).
- **Oktyabrina A at K=3 is the best RU cell so far by the measures**: note hits 0.984 (= Awata K=3), kappa 0.800,
  GigaAM recall 0.927 (Awata K=3 0.917), skipped lines 2,0,1,0 (Awata 1,1,1,1), ringing 9.8 dB (Awata 11.3),
  melody gate 4/4.
- **Oktyabrina B, the better guide on its own, is worse in ACE**: best notes of any cell (hits 0.997, kappa 0.841) but
  recall 0.809 and skipped 5,1,3,4, because ACE drops the bridge (lines 16-19, "ночь звонок не умолкал ... но
  рассказ живет у нас") in 7 of 8 B takes. The guide itself sings the bridge cleanly (GigaAM coverage 1/0.75/1/1).
  So the guide-level ranking (B over A on words) does not carry into ACE; the guide gates do not predict this.
- Copy distance: ACE's vocal sits closer to the Oktyabrina guide voice (own-guide MFCC distance 23.4 B / 25.9 A at K=3)
  than Awata covers sit to Awata (30.4); the distance to Awata is about the same in every arm (28.9-31.1). Whether
  that means "less synthetic" or "copies Oktyabrina more" is for the listening.
- metallic_buzz (provisional) fails on every K=3 take of every guide, as for A0K3; not a guide difference.

## Setup

Song v3b_ru_c1f, cover strength 1.0, capA_dry, acute RU lyrics (umka.v3b.ru.txt), noised start K=2 and K=3, seeds 1-4,
ACE-Step 1.5 turbo, harness v1.4 (GigaAM recall). Guides: Oktyabrina B = `okt_pexp60vib_var` (pexp 60 + vibrato +
tension -20, voicing 85), Oktyabrina A = `okt_pexp60vib` (pexp 60 + vibrato), Awata = `pexp60fixvib` (production).
Driver `scripts/run_cover.py` = guide_pitch_ru's with port 8245 and its own input subfolder. Awata takes reused:
`probes/workflow_check.py` (`results/workflow_check.txt`, REUSE OK) shows this driver's Awata workflow equals the stored
guide_pitch_ru K=2 and spike_no_voice A0K3 takes except staging subfolder (same file), output prefix and AAS path;
lyrics identical; Oktyabrina workflows differ from Awata's only in the guide audio. All score MIDIs md5 b4a6b1a3...
16 new takes, ~5 s each, own ComfyUI on 8245 (systemd-run MemoryMax=32G, --cache-none), stopped afterwards.

## Per arm (medians over seeds 1-4)

`results/arms_table.md` (`scripts/summarize.py`; measures as spike_no_voice). Awata distance = MFCC distance of the
separated take vocal to the Awata guide vocal; own-guide distance = same to the take's own guide; acc sim = separated
accompaniment vs the Awata guide's. Melody gate per seed vs AW_K2 (production cell): hits >= 0.883, recall >= AW_K2
same seed - 0.07.

| arm | note hits (min-max) | kappa | recall | skipped s1-s4 | ring dB | in-note c / vib | Awata dist | own dist | acc sim | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| AW_K2 (production) | 0.938 (0.883-0.980) | 0.702 | 0.853 | 5,1,1,0 | 10.6 | 9.6 / 0.34 | 29.6 | 29.6 | 0.859 | 4/4 |
| AW_K3 | 0.984 (0.975-0.994) | 0.794 | 0.917 | 1,1,1,1 | 11.3 | 11.9 / 0.36 | 30.4 | 30.4 | 0.875 | 4/4 |
| OKB_K2 | 0.897 (0.865-0.936) | 0.597 | 0.774 | 4,4,4,4 | 10.4 | 11.4 / 0.40 | 31.1 | 29.5 | 0.853 | 1/4 |
| OKB_K3 | 0.997 (0.994-1.000) | 0.841 | 0.809 | 5,1,3,4 | 10.9 | 10.9 / 0.46 | 29.7 | 23.4 | 0.875 | 3/4 |
| OKA_K2 | 0.798 (0.759-0.827) | 0.514 | 0.819 | 4,2,1,2 | 9.8 | 10.9 / 0.41 | 29.9 | 29.1 | 0.859 | 0/4 |
| OKA_K3 | 0.984 (0.976-1.000) | 0.800 | 0.927 | 2,0,1,0 | 9.8 | 11.4 / 0.45 | 28.9 | 25.9 | 0.873 | 4/4 |

Failed checks (takes of 4): AW_K2 metallic_buzz 3, start_level 1; AW_K3 buzz 4, clicks 1, ringing 1; OKB_K2 buzz 3,
start_level 1, longest_vocal_gap 1; OKB_K3 buzz 4; OKA_K2 buzz 4, melody_shape 2, reverb_late 1, start_level 1;
OKA_K3 buzz 4, reverb_late 1, start_level 1. Per-seed values in `results/arms_table.md`.

K=2 on the Oktyabrina guides loses notes (OKA 0.798, OKB 0.897): Oktyabrina in the noised start at K=2 lets ACE
wander more than Awata does; at K=3 both hold the notes.

## The bridge

`results/skipped_lines.md` (`probes/skipped_lines.py`), `results/bridge_energy.md` (`probes/bridge_energy.py`).
OKB skips lines 16-19 in every K=2 take and in s1/s4 at K=3 (s3 partly); OKA_K3 keeps them (only line 17 in s1);
Awata K=3 loses at most one line per seed. In the B takes the separated vocal drops in the bridge (-0.7 to -10.6 dB
vs verse 2; Awata takes +1 to +5 dB); ACE's ASR hypothesis shows "всегда всегда" over the bridge instead of its words.
Both Oktyabrina guides have the bridge at verse level (Awata's guide +3 dB), so the guide's level does not explain why
B drops it and A does not; the difference between them is B's tension -20 / voicing 85 (a softer, breathier render).
Not investigated further.

## Listening

`exp_output/music_symbolic/finals/mp3_guide_singers_ru/` (`scripts/make_listening.py`): 8 blind forced-choice trials,
Oktyabrina B vs Awata, each at its best K by the measures (K=3 both, `results/best_k.json`), same seed on both sides,
seeds 1-4 x two 40 s excerpts (P1 3-43 s, P2 54-94 s, as the spike), -18 LUFS, 320 kbps, metadata stripped, order and
sides random (seed 20261222). Two questions per trial: less synthetic; which to keep. Answer sheet `answers.md`;
key `results/listen_key.md` (keep from the listener); score with `python3 scripts/score_listening.py`. Pass at 7/8.
**The excerpts stop before the bridge**, so they compare voice colour and verse/chorus singing, not B's bridge loss.
I cannot listen.

## Reproduce

```
A=exp_output/guide_singers_ru/ace
python3 $A/probes/workflow_check.py > $A/results/workflow_check.txt
cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=guide-singers-ru-ace-comfy .venv/bin/python \
  main.py --listen 127.0.0.1 --port 8245 --cache-none --output-directory /home/newub/w/vamp-interface/$A/audio
bash $A/scripts/sweep.sh
python3 $A/scripts/score.py 'OK*'
bash $A/scripts/measure.sh
python3 $A/scripts/summarize.py
python3 $A/probes/skipped_lines.py > $A/results/skipped_lines.md
bash scripts/music_eval/uvrun.sh python $A/probes/bridge_energy.py > $A/results/bridge_energy.md
.venv-music/bin/python -I $A/scripts/make_listening.py
```

## Open

- Listening: Oktyabrina B vs Awata (built). The measures favour **Oktyabrina A at K=3** over both; an OKA_K3 vs AW_K3
  set (and a bridge excerpt, 104-134 s) is the natural next listening set.
- Why B drops the bridge (tension/voicing on the low bridge notes?): one cheap test is B's offsets everywhere except the
  bridge.
- K=3 as the RU production cell: now supported on three guides; EN check still pending (spike report).
- Four seeds, one song.

## Kept outside commits

Audio (`audio/cover/*.flac`, 16 takes), AAS matrices and JSONs (`aas/`), ComfyUI and harness logs (`logs/*.log`),
ComfyUI staging copies under `~/w/ComfyUI/input/guide_singers_ru_ace/`, the 16 listening MP3s and the harness
separation cache entries (`exp_output/music_eval/cache/sep/`). All regenerable with the commands above.
