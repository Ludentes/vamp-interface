## Living research indexes

One file per **active research thread**. Each index curates the dated
evidence docs in `docs/research/` into a current-belief summary plus an
ordered reading list.

**Read these first** on any fresh session before diving into dated docs.
A dated doc (`YYYY-MM-DD-*.md`) is append-only evidence; a topic index is
the *mutable interpretation layer* — it changes when our understanding
changes, and it tells you which dated docs are load-bearing vs
superseded.

### Index

| Topic | What it covers | Status |
|-------|----------------|--------|
| [manifold-geometry](manifold-geometry.md) | FluxSpace linearity in attention-cache vs image space, α-interp phase boundary, Hessian-geometry / RJF framing | live, active |
| [metrics-and-direction-quality](metrics-and-direction-quality.md) | Mahalanobis → `max_env`, ridge vs prompt-pair direction extraction, FluxSpace as winning coarse baseline; Mahalanobis-vs-Riemannian critique extension | live |
| [demographic-pc-pipeline](demographic-pc-pipeline.md) | Stage 0-4.5 staged extraction pipeline; paused at Stage 5 behind FluxSpace | live, paused |
| [arc-distill](arc-distill.md) | ArcFace identity in Flux latent space; first of three teacher-distillation-as-loss heads | live, active |
| [neural-deformation-control](neural-deformation-control.md) | LivePortrait-lineage warp-based blendshape control as complement to LoRA sliders | live, active |
| [personalive-acceleration](personalive-acceleration.md) | PersonaLive inference acceleration: SDPA → torch.compile → torch_tensorrt, 3-probe gate, +77% from torch_tensorrt fixes | live, active |
| [arkit-bridge](arkit-bridge.md) | ARKit Live Link → PersonaLive implicit-keypoint head + closed-form pose. Student v2_120k, EULER_SIGNS=(+1,-1,+1), F=I | shipped 2026-05-06 |
| [arkit-controlnet](arkit-controlnet.md) | ARKit-blendshape ControlNet on FLUX — InfiniteYou/InfuseNet spatial-control slot re-purposed for a FLAME-render expression channel over an ArcFace-steady identity. CFM-grounded loss; `reverse_index` is the corpus | live, new 2026-05-16 |
| [liveportrait-stylized](liveportrait-stylized.md) | LP-fast renderer tolerant of stylized anchors. G-LoRA on SPADE γ/β via FFHQ-family W-pair; Flux→StyleGAN2 importer bridge unlocks unbounded style-pack supply | live, active |
| [music-generation](music-generation.md) | OSS music-gen models × ComfyUI support; ACE-Step 1.5 turbo picked as new-dev onboarding exercise (<10 s/song on 3090, native in core) | live, new 2026-07-16 |
| [reusable-finds](reusable-finds.md) | Finds that may serve another project later: what, for what else, what stands in the way | live, new 2026-12-25 |
| [archived-threads](archived-threads.md) | Superseded dated docs with reasons — *read to decide what NOT to mine for current truth* | archive |

### Maintenance rule

When you add a dated research doc under `docs/research/`, update the
matching topic index *in the same commit*. New thread → new topic file
and a row in this table. Superseded thread → mark status and leave the
index as provenance.

### Discipline for research documents

- **Same turn:** an idea, table, diagnosis or decision from chat goes into a dated document, the topic index and, if work follows, `docs/music-backlog.md` or the thread's own list.
- **Sources at read time** with `scripts/research/save_source.py`; cards and fetch log go to git, raw copies and text do not.
- **Say what was not read or not tested.** A search summary is not a source.
- **A changed belief:** fix the index; in the old document add a dated correction, or set `status: superseded` with `superseded_by`.
- **Useful elsewhere?** One row in `reusable-finds.md`.
- **Before the commit:** `python3 scripts/research/check_docs.py`. It checks frontmatter, topic, index entry, numbered headings and source logs from 2026-12-01 on. Older documents are fixed when touched.
- **Before something is built on a document:** a hostile review by a fresh reader, saved, and its findings folded in.
