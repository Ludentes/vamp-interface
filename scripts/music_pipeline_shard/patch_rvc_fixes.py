"""Apply env-gated RVC fixes to a TTS-Audio-Suite checkout (pinned at 3268e152). Idempotent.

With RVC_FIXES=1 in the ComfyUI server's environment the patched code paths apply; without it, behaviour is stock.
Fixes (see docs/research/sources/2026-12-20-music-pipeline-arch/report-rvc.md):
  F1 coarse-pitch bins f0_max 1600 -> 1100 (training contract)       vc_infer_pipeline.py pipeline()
  F2 ContentVec hidden_states[output_layer] not [output_layer-1]     lib/infer_pack/loaders.py (both paths)
  F3 index search k=8 with inverse-square weights (upstream), not k=1 vc_infer_pipeline.py vc()
  F4 peak-normalise only on overflow, not always to 0.99             vc_infer_pipeline.py pipeline()
  F5 fixed seed for the VITS prior sample                            vc_infer_pipeline.py pipeline()
  F6 RMVPE voicing threshold 0.03 -> 0.3, 5-frame median on rmvpe/fcpe f0   pitch_extraction.py

Usage: python -I patch_rvc_fixes.py <TTS-Audio-Suite dir>
"""
import sys
from pathlib import Path

GATE = 'os.environ.get("RVC_FIXES") == "1"'

EDITS = {
    "engines/rvc/impl/vc_infer_pipeline.py": [
        ("score, ix = index.search(npy, k=1)",
         f"score, ix = index.search(npy, k=8 if {GATE} else 1)  # RVC_FIXES F3"),
        ("        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode=\"reflect\")\n        inp_f0 = None\n",
         "        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode=\"reflect\")\n        inp_f0 = None\n"
         f"        if {GATE}:  # RVC_FIXES F1 + F5\n"
         "            f0_max = 1100\n"
         "            torch.manual_seed(1234)\n"),
        ("        audio_max = np.abs(audio_opt).max() / 0.99\n",
         "        audio_max = np.abs(audio_opt).max() / 0.99\n"
         f"        if {GATE}:  # RVC_FIXES F4: scale only on overflow (audio_opt is float in [-1,1] here)\n"
         "            audio_max = max(audio_max, 1.0)\n"),
    ],
    "engines/rvc/impl/lib/infer_pack/loaders.py": [
        ("features = outputs.hidden_states[output_layer - 1]",
         "features = outputs.hidden_states[output_layer if __import__('os').environ.get('RVC_FIXES') == '1' else output_layer - 1]  # RVC_FIXES F2"),
        ('["hidden_states"][output_layer-1]',
         "[\"hidden_states\"][output_layer if __import__('os').environ.get('RVC_FIXES') == '1' else output_layer-1]  # RVC_FIXES F2"),
    ],
    "engines/rvc/impl/pitch_extraction.py": [
        ("return self.model_rmvpe.infer_from_audio(x, thred=0.03)",
         f"return self.model_rmvpe.infer_from_audio(x, thred=0.3 if {GATE} else 0.03)  # RVC_FIXES F6"),
        ("            if f0_method == 'harvest' and filter_radius > 2:\n",
         f"            if {GATE} and f0_method in ('rmvpe', 'rmvpe+', 'fcpe'):  # RVC_FIXES F6\n"
         "                f0 = signal.medfilt(f0, 5)\n"
         "            if f0_method == 'harvest' and filter_radius > 2:\n"),
    ],
}


def main():
    root = Path(sys.argv[1])
    for rel, edits in EDITS.items():
        p = root / rel
        s = p.read_bytes().decode("utf-8")  # keep CRLF files CRLF (loaders.py is CRLF)
        crlf = "\r\n" in s
        if crlf:
            s = s.replace("\r\n", "\n")
        for old, new in edits:
            if new in s:
                print(f"already: {rel}: {new.splitlines()[0][:70]}")
                continue
            n = s.count(old)
            if n != 1:
                raise SystemExit(f"anchor found {n}x (need 1) in {rel}: {old[:70]!r}")
            s = s.replace(old, new)
            print(f"patched: {rel}: {new.splitlines()[0][:70]}")
        p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))


if __name__ == "__main__":
    main()
