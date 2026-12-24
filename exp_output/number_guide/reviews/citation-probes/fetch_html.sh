#!/bin/bash
# arXiv PDFs time out at 60 s from here, so fetch the HTML editions (arxiv.org/html, then ar5iv).
cd /home/newub/w/vamp-interface
A=docs/research/sources/2026-12-24-number-guide
S="python3 scripts/research/save_source.py $A"
one(){ id=$1; slug=$2
 $S https://arxiv.org/html/$id $slug | grep -q '"error"' || { echo "ok $slug"; return; }
 $S https://ar5iv.labs.arxiv.org/html/$id $slug-ar5iv | grep -q '"error"' && echo "FAIL $slug" || echo "ok-ar5iv $slug"; }
while read id slug; do one $id $slug; done <<L
2410.13835 active-dormant-heads
2004.10102 attention-not-only-weight
2605.09313 sinks-in-dit
2607.19139 template-tokens-registers-dit
2501.06751 padding-tone
2509.09987 whisper-internal-aligner
2406.17957 llm-tts-monotonic
2404.19723 attention-constrained-tts
2609.16989 laci-longform-tts
1902.10186 attention-not-explanation
1908.04626 attention-not-not-explanation
2602.23783 diffusion-probe
2603.02829 probe-select
2508.15773 group-inference
2503.10637 distill-diversity-control
2602.03139 dp-dmd
2407.05000 lora-ga
2502.01235 lora-one
2410.21228 lora-vs-ft-illusion
2405.09673 lora-learns-less
2012.13255 intrinsic-dim-ft
2303.06296 attention-entropy-collapse
1706.03762 attention-is-all-you-need
2405.16002 sgd-tiny-subspaces
2208.01626 prompt-to-prompt
2301.13826 attend-and-excite
1601.04811 nmt-coverage
L
$S https://huggingface.co/blog/kelseye/training-strategies-of-z-image-turbo z-image-turbo-training-blog | cut -c1-250
$S https://core.ac.uk/download/483870234.pdf tts-attention-errors-2021-pdf | cut -c1-250
