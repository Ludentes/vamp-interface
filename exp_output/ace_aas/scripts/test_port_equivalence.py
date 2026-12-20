"""Port check: our node's scorer/aligner vs the pinned upstream code on random attention tensors.

Run with the ComfyUI venv (needs comfy importable and numba):
  /home/newub/w/ComfyUI/.venv/bin/python exp_output/ace_aas/scripts/test_port_equivalence.py
Upstream is imported from the local pinned clone (not copied into the repo).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
UP = REPO / "docs/research/sources/2026-12-20-music-pipeline-arch/repos/ACE-Step-1.5"
COMFY = Path("/home/newub/w/ComfyUI")
sys.path.insert(0, str(UP))
sys.path.insert(0, str(COMFY))

import types  # noqa: E402

# Bypass acestep/core/scoring/__init__.py (it pulls loguru and the LM scorer); load only the files we port.
for name in ("acestep", "acestep.core", "acestep.core.scoring"):
    m = types.ModuleType(name)
    m.__path__ = [str(UP / name.replace(".", "/"))]
    sys.modules[name] = m
from acestep.core.scoring.dit_score import MusicLyricScorer  # noqa: E402
from acestep.core.scoring.dit_alignment import MusicStampsAligner  # noqa: E402

spec = importlib.util.spec_from_file_location("aas_node", COMFY / "custom_nodes/ace_lyric_coverage/__init__.py")
node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node)

VOCAB = {0: "[", 1: "verse", 2: "]", 3: "\n", 4: " hello", 5: " world", 6: ",", 7: " la"}


class FakeTok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(VOCAB[i] for i in ids)


def main():
    tok = FakeTok()
    cfg = node.DEFAULT_LAYERS_CONFIG
    rng = np.random.default_rng(0)
    worst = {"score": 0.0, "stamps": 0.0}
    for trial in range(20):
        n_tok = int(rng.integers(10, 60))
        frames = int(rng.integers(50, 300))
        ids = [0, 1, 2, 3] + list(rng.integers(3, 8, n_tok - 4))
        logits = torch.tensor(rng.normal(size=(24, 16, frames, n_tok + 5)) * 3, dtype=torch.float32)
        probs = torch.softmax(logits, -1).transpose(-1, -2)[:, :, :n_tok]  # [L, H, tokens, frames]
        # upstream path (lyric_score.py:166-190)
        up = MusicLyricScorer(tok)
        info = up.lyrics_alignment_info(attention_matrix=probs, token_ids=ids, custom_config=cfg,
                                        return_matrices=False, medfilt_width=1)
        up_res = up.calculate_score(energy_matrix=info["energy_matrix"], type_mask=info["type_mask"],
                                    path_coords=info["path_coords"])["lyrics_score"]
        ours, energy, path, tmask = node.lyrics_score(probs, ids, lambda x: tok.decode(x), cfg)
        assert np.array_equal(path, info["path_coords"]), "DTW path differs"
        assert np.allclose(energy, info["energy_matrix"]), "energy differs"
        worst["score"] = max(worst["score"], abs(up_res - ours["lyrics_score"]))
        # timestamps (lyric_timestamp.py:105-121)
        al = MusicStampsAligner(tok)
        ai = al.stamps_align_info(attention_matrix=probs, lyrics_tokens=ids, total_duration_seconds=120.0,
                                  custom_config=cfg, return_matrices=False, violence_level=2.0, medfilt_width=1)
        up_ts = al.token_timestamps(ai["calc_matrix"], ids, 120.0)
        calc, _ = node.bidirectional_consensus(node.select_heads(probs, cfg), 2.0, 1)
        dec = node.decode_incremental(lambda x: tok.decode(x), ids)
        our_ts = node.token_timestamps(calc, ids, 120.0, dec)
        d = max(max(abs(a.start - b[0]), abs(a.end - b[1])) for a, b in zip(up_ts, our_ts))
        worst["stamps"] = max(worst["stamps"], d)
    print("max |score diff| =", worst["score"], " max |timestamp diff| s =", worst["stamps"])
    assert worst["score"] == 0.0 and worst["stamps"] < 1e-6
    print("PORT OK (20 random trials)")


if __name__ == "__main__":
    main()
