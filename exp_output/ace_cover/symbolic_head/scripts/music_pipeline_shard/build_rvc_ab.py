"""Build one RVC-only workflow (API format) per (vocal input x RVC setting) for the A/B round.

Node mapping (TTS-Audio-Suite rvc_engine_node.py:245-247): index_ratio -> index_rate,
consonant_protection -> protect (LOWER = more protection on unvoiced frames), volume_envelope -> rms_mix_rate.

Usage: python build_rvc_ab.py <lang> <input_name_in_comfy_input_dir> <input_tag> <out_dir>
Writes <out_dir>/rvc_<lang>_<input_tag>_<setting>.json for every setting in SETTINGS. Settings whose name ends in
"fixed" must be queued on a server started with RVC_FIXES=1, the rest on a stock server (run_ab.ps1 does this).
"""
import json
import sys
from pathlib import Path

SETTINGS = {
    # old = what run2/run3 used
    "S0old": dict(index_ratio=0.75, consonant_protection=0.25, volume_envelope=0.25, f0="rmvpe", hop=128),
    "S1rmvpe": dict(index_ratio=0.40, consonant_protection=0.33, volume_envelope=0.25, f0="rmvpe", hop=128),
    "S2fcpe": dict(index_ratio=0.40, consonant_protection=0.33, volume_envelope=0.25, f0="fcpe", hop=128),
    # S3crepe dropped: mangio-crepe has no unvoiced detection here, so protect is inert (report-rvc.md)
    # S4fixed: S1 settings, but run on a server started with RVC_FIXES=1 (patch_rvc_fixes.py)
    "S4fixed": dict(index_ratio=0.40, consonant_protection=0.33, volume_envelope=0.25, f0="rmvpe", hop=128),
}


def build(lang, input_name, input_tag, name, s):
    prefix = f"music_ab/{lang}/{input_tag}_{name}"
    return {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": input_name}},
        "2": {"class_type": "RVCPitchOptionsNode", "inputs": {"pitch_detection": s["f0"], "crepe_hop_length": s["hop"],
                                                              "filter_radius": 3, "f0_autotune": False, "use_cache": False,
                                                              "batch_size": 1}},
        "3": {"class_type": "RVCEngineNode", "inputs": {
            "pitch": 0, "index_ratio": s["index_ratio"], "consonant_protection": s["consonant_protection"],
            "volume_envelope": s["volume_envelope"], "hubert_model": "content-vec-best: Content Vec 768 (Recommended)",
            "rvc_pitch_options": ["2", 0], "output_sample_rate": 44100, "enable_custom_chunking": False, "device": "cuda"}},
        "4": {"class_type": "LoadRVCModelNode", "inputs": {"model": "Sayano.pth", "index_mode": "auto", "index_file": "",
                                                           "auto_download": False}},
        "5": {"class_type": "UnifiedVoiceChangerNode", "inputs": {
            "TTS_engine": ["3", 0], "source_audio": ["1", 0], "narrator_target": ["4", 0],
            "refinement_passes": 1, "max_chunk_duration": 30, "chunk_method": "smart"}},
        "6": {"class_type": "SaveAudio", "inputs": {"audio": ["5", 0], "filename_prefix": prefix}},
    }


if __name__ == "__main__":
    lang, input_name, input_tag, out = sys.argv[1:5]
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, s in SETTINGS.items():
        Path(out, f"rvc_{lang}_{input_tag}_{name}.json").write_text(
            json.dumps(build(lang, input_name, input_tag, name, s), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
