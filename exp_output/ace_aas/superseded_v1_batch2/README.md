# Superseded: node v1 (batch-of-2 scoring pass)

Results produced before the code review found that the node's batch-2 forward gave row 0 (lm) two timbre tokens and
row 1 (dit) two zero keys (ComfyUI sets refer_audio_order_mask = zeros(B), ace_step15.py:1129-1130 and 453-482).
Upstream gives each row one timbre token. Node v2 runs two batch-1 passes. Kept for comparison only; see ../report.md.
