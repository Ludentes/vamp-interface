# Community reception: YuE2-3B and MiniMax Music 3 vs ACE-Step 1.5 (2026-12-06)

Saved by the parent session from the research subagent's handback (the
subagent was blocked from writing this file). Content is the subagent's report;
thread text it relied on is flattened in `scratch/`, raw pages in `raw/`,
GitHub API dumps in `gh/`.

## Bottom line

- **Onboarding: keep ACE-Step 1.5 turbo AIO; don't rewrite around another model.**
  - Only model with seconds-per-try reports: 3090 ≈ 20 s in native ComfyUI after
    the February fix; 4090 8 s warm (October).
  - Single checkpoint, no open NVIDIA complaints since February, MIT-licensed.
  - YuE2 probably 20–60 s per short clip on a 3090 but unmeasured and
    seed-dependent. MiniMax Music 3 takes minutes per song on any consumer GPU.
- **Best sound: YuE2 ≈ MiniMax Music 3, both ahead of ACE-Step.** YuE2 has the
  most enthusiastic hands-on fans; MiniMax has the only blind-panel result (which
  did not include YuE2 or ACE-Step). Low confidence: Reddit unreachable.
- Suggestion: optional "next step: try YuE2 for better vocals (non-commercial,
  slower)" box; keep ACE-Step as the core path.

## Coverage and gaps

- **Reddit: none directly.** old.reddit `.json` 403 (logged); WebFetch refuses
  reddit.com; `site:reddit.com` searches empty; a Reddit-mirror probe was
  blocked by the permission classifier and not worked around. All Reddit content
  is second-hand via chsami.com, airmore.ai, Sogni. Biggest gap.
- YouTube: only two video-summary write-ups (MindStudio, pommedeterre.ru); no
  comments. X/Bluesky not reached.
- Reached: HN via Algolia (6 searches, 10 threads); GitHub issue lists for the
  three model repos + 6 searches on Comfy-Org/ComfyUI (~45 threads with
  comments); HF discussions (7 repos, 41 threads); Artificial Analysis Music
  Arena v1.1 via two write-ups (AA's own pages 404); ~15 blogs/Civitai/reviews.

## Volume of discussion

| Signal | YuE2 | MiniMax Music 3 | ACE-Step 1.5 |
|---|---|---|---|
| HN launch thread | **109 pts / 101 comments** (2026-09-11), mostly philosophy | 7 pts / 0 (2026-08-13) | small posts, ≤6 pts |
| Model-repo GitHub issues | **132** since 09-09 | **13** total | 126 since 07-01 (1,259 since Jan) |
| ComfyUI issue search hits | 53 | ~85 (mixed with MiniMax H3 video) | 104 |
| HF discussions (upstream + Comfy-Org repack) | 36 + 20 | 30 + 19 | 33 + 13 (XL-turbo) + 20 (Comfy files) |
| Third-party apps/node packs | many: YuE2-Studio, Ruach, Plenio, OpenSuno, yue2.cpp, audio.cpp, 5+ ComfyUI packs, LoRAs, merges | few | mature since Feb |

YuE2 has momentum since September; MiniMax burst mid-August, faded by
September; ACE-Step steady baseline, recent posts mostly licensing and apps.

Astroturf/self-promotion flags: YuE2 HF discussions full of studio authors
promoting their apps (Ruach — posts co-written "with Claude", Plenio,
YuE2-Studio, Pocketanthem, Colab links). Vendors with real measurements: Sogni
(hosts MiniMax + ACE, bills per render), Quantslant (Hangar app) — numbers used,
framing discounted. SEO "best of 2026" pages (songcreator, boppy, airmore,
creativeainews, intelligentliving) archived, not relied on. HN "BitSong AI"
(2026-12-01) is crypto-token promotion. Several issues visibly LLM-written
(ComfyUI#17771, #16409; MiniMax-Music3#2; YuE#258) — concrete numbers kept.

## YuE2-3B

### Quality
- "YuE2 is in my opinion currently the only local tool challenging the quality
  of Suno (ACE Step is not even close)." (pierrecinema/ai-music-studio#172,
  2026-11-29)
- "Works relatively stable for me, even on a 10GiB GPU … YuE2 even at Q8 is
  vastly superior [to MiniMax Music3]." (thygrrr, YuE#163, 2026-09-11)
- "The music that YuE2 makes is cleaner than Minimax Music 3, but I can't make
  it generate anything that isn't extremely bland. Songs fail to develop … stuck
  in the intro … extremely music-school-ey." (HN 49654504, 2026-09-11)
- "The vocals … are so very clearly AI. I find Suno's much more credible."
  (HN, 2026-09-11)
- Musicians like score-first: "band-in-a-box on steroids"; old MIDI comes back
  as melodically accurate covers (vunderba, HN 49734955, 50631505; samples at
  mordenstar.com).
- YouTube review via MindStudio (second-hand): close to Suno V6 on hip-hop and
  instrumentals; weaker on arena rock; vocals "thin or slightly synthetic",
  cymbal shimmer; 3-min song ≈ 1 min.
- Lyric intelligibility (Quantslant, Whisper, RTX 4090, 2026-10-17): Polish
  ACE 95.6 %, YuE2 91.2 %, MiniMax 89.2 %; English (one attempt each) YuE2
  100 %, ACE 96.1 %, MiniMax 92.1 %. YuE2 most variable (repeats/skips lines).

### Weaknesses
- Instrumentals unreliable (YuE#172, 8 comments; Comfy-Org/YuE2 #3, 18
  comments); workarounds ~5/10 or leave "vocal chops"; official fix is an agent
  skill outside ComfyUI.
- Rock/metal drift to pop/country ("always ends up producing slower american
  country style", HF #10).
- "AI sand" artifacts (r/StableDiffusion launch thread via airmore.ai —
  unverified).
- Same young female voice regardless of prompt (HF #21, Comfy-Org #8).
- ~1 in 3–4 runs cacophony, 4–5× longer (Comfy-Org/YuE2 #17).
- Songs sometimes truncated before lyrics end (Comfy-Org #6).
- BPM/rhythm only soft; groove changes with seed (YuE#258, HF #8).

### Speed and VRAM
- RTX 5090 native template int8: 19–20 s total; music stage hit 3,000-token
  budget ≈120 s audio (Comfy core dev rattus128, ComfyUI#16626, 2026-09-28).
- RTX 4080 native 0.36: 3:16 song in 95 s (Civitai article 35520).
- RTX 4090: 3.6-min song ≈71 s (chsami); ~2-min songs in 1–2 min, bf16 peak
  13–16 GB (Quantslant); "bf16 ≈ real time, int8 ≈ 0.7× real time"
  (pierrecinema#172).
- RTX 3060 12 GB: 7.5 GB peak (Civitai workflow 3050253).
- RTX 3050 4 GB: >2 h/song, 5 min with unmerged community PR (ComfyUI#16409).
- RTX 3090: no native timing. One 2026-09-13 report (pre-CUDA-graph) said
  Generate Music ran at real time with idle GPU fan — likely CPU fallback (PR
  #16250). Extrapolation 20–45 s for a 30–60 s clip — unverified.

### Setup and reliability
- "Missing nodes" for stable-channel users in September.
- Turing/GTX 16xx: int8 text encoder falls back to CPU ("Expected a cuda
  device, but got: cpu"), ComfyUI#16365 (6 comments; one user lost a day).
- Queue hangs after one job on Windows (#16416).
- int8 pure noise for one user (#16250).
- Apple MPS memory blowups (#17092, #17305).
- 38-layer fine-tunes silently lost 10 layers per tower (#18125, fixed
  2026-12-02).

### License (active, unresolved)
- HF #27: can outputs be monetised? 5 comments, 10-01→11-17, no maintainer reply.
- Comfy-Org/YuE2 #6 (11 comments): should Comfy ship an NC model in core?
- "Individuals may monetise" rests on an unverified tweet.
- Quantslant and chsami tell readers not to use it for anything they sell.

## MiniMax Music 3

### Quality
- Only blind ranking: Artificial Analysis Music Arena v1.1 (October, recruited
  panel) — **top open-weights model**; #11 vocals, #13 instrumentals; it is the
  1000-Elo anchor; Stable Audio 3 Medium 998 instrumentals, Suno v6 1142.
  Write-ups don't mention YuE2 or ACE-Step. Known only via alphasignal and vozmi
  write-ups (AA page 404).
- "music quality look like suno V3.5" / "At least the output is cleaner than
  ace-step." (HF #4, 2026-08-13)
- "It does sound great … [but] 12 minutes just for a 2:30 song." (Comfy-Org #9,
  12 comments)
- Contra: "ACE-STEP turbo … 3 min song in a minute and half … highest quality
  that even beats MinMax." (Comfy-Org #15)
- Sogni's paraphrase of Reddit (unverified): "AceStep is ahead in creativity,
  MiniMax has better sound quality"; weak on metal/rock/EDM/experimental; vocals
  "smoother" but "emotionally flatter".
- Structure: reorders verses, cuts short (73–111 s vs 150 s limit, Quantslant);
  never finishes lyrics (MiniMax-Music3#1).

### Weaknesses
- No consistent instrumentals; sings with empty lyrics (HF #23, MM3#4).
- Long instrumentals collapse after 10–20 s into "radio station-surfing"
  montage with hallucinated lyrics (MM3#7, two 12 GB GPUs).
- No covers/reference audio — no audio encoder released ("useless" without,
  HF #9); community encoders later.

### Speed (8B planner writes 25 fps autoregressively)
- RTX 3090 (diffusers, not ComfyUI): 2:08–3:15 songs in 195–284 s ≈1.55 s
  compute per audio second (MM3#2).
- RTX 5090 native ComfyUI: 159 s song in 143.6 s; Sogni 4–5 min per 2½-min song;
  Sogni estimates 6½–8½ min on 4090.
- RTX 5070 Ti 16 GB: 13–14 min/song initially; 3–4 min after `--cuda-device 0`
  fix (AR stage 7→50 it/s); dynamic-VRAM crashes every 2–5 runs.
- RTX 3060 12 GB: AR stage projected 3 h.
- int8 ConvRot very slow without cu130 + Triton (Sogni 4× slower until noticing
  `backend cuda: disabled`).
- Template pulls ~15 GB.

### Setup and reliability
- int8 path breaks without PyTorch cu130 (ComfyUI#15604, #15605).
- Access violation loading text encoder on Windows (#15635).
- AMD fp16 all-NaN audio (#16249, #16316).
- README low-VRAM snippet "counter-productive" (MM3#2).

### License
Few complaints; one request to include upstream Apache/MIT notices.

## ACE-Step 1.5 (baseline)

### Quality
- "Suno 3.5–4 but open source" (HF #9).
- Complaints: robotic uniform vocals, weak dynamics, rigid drums (XL-turbo #9);
  dropped syllables on long lyrics (#26); bias to Asian female voices, crunchy
  top end (#15); Chinese mispronunciations; persistent A3 drone in XL-SFT
  (Comfy files #16); "cheap ambient and pop" when asked for dubstep.
- Positives: most consistent lyric adherence (Quantslant); exact durations and
  BPM/key controls; cover/repaint modes; one listener preferred ACE over Stable
  Audio 3 in 4/5 blind instrumental comparisons (HF #31).

### Speed in native ComfyUI
- February launch: LM step very slow ("Terribly slow speeds", ComfyUI#12271, 22
  comments; "10 times slower than diffusers", #12275). After comfyanonymous's
  fix a **3090 user measured ~19 s text encoder + ~1 s diffusion**. Turning off
  `generate_audio_codes` is fast but mostly silence.
- Aug–Sep: CUDA graphs and KV-cache for the ACE LM (#15694, #16461).
- Recent: 4090 8 s warm (Quantslant, Oct); 5090 ~25 s warm for 2½-min song on XL
  Turbo (Sogni).
- No 3090 ComfyUI timing since September; expected <20 s for 30–60 s clip
  (inference).
- Remaining native bugs mainly AMD/Windows memory regressions (#15973, #17771).

### License
MIT claimed but weights repo has no LICENSE file. Commercial users keep asking
(HF #27, #33, latest 2026-12-04). Maintainer 11-09: weights "can be used
commercially", file promised; still missing 11-24.

## Other models

Nothing else crowned. Stable Audio 3 Medium ties MiniMax on AA instrumentals but
is instrumental-only. LeVo 2, HeartMuLa, MuLaCover, Shao: almost no hands-on
discussion (HeartMuLa ≤5-pt HN posts). DiffRhythm 2 fails on non-EN/ZH lyrics.
Community model work is mostly YuE2 fine-tune merges (Ruach, CC BY-NC-SA,
self-published Suno comparisons) and LoRAs. "ACE Music v1" topped crafiq.ai's
open ranking — unverified.

## Verdict

Onboarding (<~30 s/try on 3090, motivating sound, native ComfyUI, no custom
nodes): **ACE-Step 1.5 turbo AIO wins** — speed (seconds vs unmeasured/seed-
dependent YuE2 with 4–5× cacophony runs vs measured minutes for MiniMax);
reliability (clean NVIDIA record since Feb vs YuE2 CPU-fallback/queue-hang/
int8-noise trail vs MiniMax cu130 + flags + 15 GB); licence (MIT pending file vs
YuE2 NC — "can I post this?" with no clean answer); teaching value (explicit
BPM/key/duration/seed, exact durations; YuE2's ABC step and LM-decided length
are advanced).

Sound (low confidence): YuE2 ≈ MiniMax Music 3 > ACE-Step.

## Unverified

- 3090 native-ComfyUI timings for YuE2 and for ACE-Step after September.
- r/StableDiffusion threads known only second-hand: comments/1wc2rf0 (YuE2
  launch), 1wgorug ("yue2_is_the_first_real_suno_local_model"), 1weuhip (cover).
- Whether AA arena evaluated YuE2/ACE-Step.
- YuE2 team tweet on individual commercial use.
