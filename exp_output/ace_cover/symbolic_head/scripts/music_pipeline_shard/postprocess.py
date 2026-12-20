"""Post-RVC repair, mix and master for one pipeline run (runs locally on Linux, no GPU).

Chain (from docs/research/sources/2026-12-20-music-postprocessing/report.md, step D-H):
  vocal (RVC, mono) --ffmpeg--> adeclick -> highpass 90 Hz -> dynamic cut around 3.5 kHz (only when hot)
                                -> deesser
                    --pedalboard--> compressor (2.5:1) -> level-matched to the original separated vocal
                                -> dry vocal centred + stereo reverb send
  + instrument stem --> sum -> bus compressor (light) -> limiter
  --ffmpeg loudnorm, two-pass--> -14 LUFS integrated, -1 dBTP

Usage: uv run --with pedalboard --with soundfile --with numpy --with pyloudnorm \
         python postprocess.py <run_dir> [--declick-threshold 4] [--tag v1]
Writes <run_dir>/5_vocal_repaired_<tag>.flac, 6_master_<tag>.flac and postprocess_<tag>.json.
"""
import argparse
import glob
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import soundfile as sf

SR = 44100


def latest(run, stem):
    return sorted(glob.glob(f"{run}/{stem}_*.flac"))[-1]


def ffmpeg(src, dst, af):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", af, "-ar", str(SR), dst], check=True)


def lufs(x):
    return pyln.Meter(SR).integrated_loudness(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--declick-threshold", type=float, default=4.0)
    ap.add_argument("--harsh-hz", type=float, default=3500.0)
    ap.add_argument("--harsh-ratio", type=float, default=3.0)
    ap.add_argument("--reverb-wet", type=float, default=0.18)
    ap.add_argument("--vocal-offset-db", type=float, default=0.0, help="vocal level relative to the ACE balance")
    ap.add_argument("--target-lufs", type=float, default=-14.0)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rvc", help="override: RVC vocal file (default: latest 33_3_vocals_rvc in run)")
    ap.add_argument("--out-dir", help="override: where outputs go (default: run dir)")
    a = ap.parse_args()
    run = Path(a.run)

    rvc = a.rvc or latest(run, "33_3_vocals_rvc")
    orig_voc, inst = latest(run, "12_2_vocals"), latest(run, "13_2_instruments")
    dest = Path(a.out_dir) if a.out_dir else run
    dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        # 1. Vocal repair (ffmpeg)
        rep = f"{td}/rep.wav"
        af = ",".join([
            f"adeclick=threshold={a.declick_threshold}",
            "highpass=f=90:poles=2",
            f"adynamicequalizer=dfrequency={a.harsh_hz}:dqfactor=1.2:tfrequency={a.harsh_hz}:tqfactor=1.2"
            f":mode=cutabove:auto=adaptive:ratio={a.harsh_ratio}:attack=5:release=120",
            "deesser=i=0.4:m=0.5:f=0.5",
        ])
        ffmpeg(rvc, rep, af)
        v, _ = sf.read(rep, always_2d=True)
        v = v.mean(1).astype(np.float32)

        # 2. Vocal dynamics and level (pedalboard), matched to the original separated vocal's loudness
        v = pb.Pedalboard([pb.Compressor(threshold_db=-22, ratio=2.5, attack_ms=8, release_ms=120)])(v, SR)
        ov, _ = sf.read(orig_voc, always_2d=True)
        target_v = lufs(ov) + a.vocal_offset_db
        v = v * 10 ** ((target_v - lufs(v)) / 20)
        sf.write(dest / f"5_vocal_repaired_{a.tag}.flac", v, SR)

        # 3. Stereo: dry vocal centred + stereo reverb send
        dry = np.stack([v, v])
        wet = pb.Pedalboard([pb.Delay(delay_seconds=0.03, feedback=0.0, mix=1.0),
                             pb.Reverb(room_size=0.6, damping=0.5, wet_level=1.0, dry_level=0.0, width=1.0)])(dry, SR)
        voc = dry + a.reverb_wet * wet

        # 4. Mix with instruments, light bus compression, limiter
        ins, _ = sf.read(inst, always_2d=True)
        ins = ins.T.astype(np.float32)
        n = min(ins.shape[1], voc.shape[1])
        mix = ins[:, :n] + voc[:, :n]
        mix = pb.Pedalboard([pb.Compressor(threshold_db=-16, ratio=1.5, attack_ms=30, release_ms=250),
                             pb.Limiter(threshold_db=-2.0, release_ms=100)])(mix, SR)
        premaster = f"{td}/premaster.wav"
        sf.write(premaster, mix.T, SR, subtype="FLOAT")

        # 5. Master: two-pass loudnorm to target LUFS / -1 dBTP
        p1 = subprocess.run(["ffmpeg", "-hide_banner", "-i", premaster, "-af",
                             f"loudnorm=I={a.target_lufs}:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
                            capture_output=True, text=True, check=True).stderr
        m = json.loads(p1[p1.rindex("{"):p1.rindex("}") + 1])
        ln = (f"loudnorm=I={a.target_lufs}:TP=-1:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
              f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
        out = dest / f"6_master_{a.tag}.flac"
        ffmpeg(premaster, str(out), ln)

    rec = {"args": vars(a), "inputs": {"rvc": rvc, "orig_vocals": orig_voc, "instruments": inst},
           "vocal_filter": af, "loudnorm_pass1": m, "outputs": [str(dest / f"5_vocal_repaired_{a.tag}.flac"), str(out)]}
    (dest / f"postprocess_{a.tag}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["outputs"]))


if __name__ == "__main__":
    main()
