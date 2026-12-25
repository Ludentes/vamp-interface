"""Test only: with ACE_ROUNDING=clip, ComfyUI rounds the guide's codes as ACE's authors do (clip, not a second tanh)."""
import os
from comfy.ldm.ace import ace_step15 as a
NODE_CLASS_MAPPINGS = {}
if os.environ.get("ACE_ROUNDING") == "clip":
    def bound(self, z):
        n = self._levels.to(z) - 1
        return 2 / n * (n * (z.clamp(-1, 1) + 1) / 2 + .5).floor() - 1
    a.FSQ.bound = bound
    print("ACE_ROUNDING clip on", flush=True)
