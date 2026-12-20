#!/usr/bin/env bash
# Re-run the lyric-import / shared-tempo spike end to end (CPU only, ~2 min after installs).
# Installs live outside the repo (see ../report.md, "Installed"):
#   /home/newub/w/openutau/src          OpenUtau @3e6360b2 (build Core via the harness below)
#   /home/newub/w/dotnet/sdk            .NET SDK 10.0.405 (dotnet-install.sh --channel 10.0)
#   /home/newub/w/openutau/xdg-data     OpenUtau data dir; CHiAKi v1.8.1 unzipped into OpenUtau/Singers/Chiaki
#   /home/newub/w/pianist-transformer   PianistTransformer @747df2d1, .venv (py3.11, torch 2.7.1+cpu), models/sft
#   /home/newub/w/sfizz/build/clients/sfizz_render   sfizz @8f58bd97
#   /home/newub/w/salamander/sfz        SalamanderGrandPiano @3382bf94
# Note: Pianist Transformer samples (temperature 1.0); the seed is fixed (0) but the rubato is only reproducible
# with the same torch build and thread count.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SPIKE="$(dirname "$HERE")"
REPO="$(cd "$SPIKE/../../.." && pwd)"
P="$SPIKE/project"
mkdir -p "$P/openutau" "$SPIKE/audio"
export CUDA_VISIBLE_DEVICES=""   # CPU only
export DOTNET_ROOT=/home/newub/w/dotnet/sdk PATH=/home/newub/w/dotnet/sdk:$PATH DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
export XDG_DATA_HOME=/home/newub/w/openutau/xdg-data XDG_CACHE_HOME=/home/newub/w/openutau/xdg-cache

# 1. Score: verse (bars 1-8) MusicXML via the repo exporter, alter probe, piano score from the chord track.
cd "$REPO"
uv run --no-project --with music21 --with numpy --with pronouncing --with miditoolkit \
    python "$HERE/make_score.py" "$P"

# 2. Piano performance + tempo map (Pianist Transformer, CPU), and the tempo-following probe.
PT=/home/newub/w/pianist-transformer
PYTHONPATH=$PT/src $PT/.venv/bin/python "$HERE/perform_piano.py" "$P" --seed 0
PYTHONPATH=$PT/src $PT/.venv/bin/python "$HERE/probe_pt_tempo.py" "$P" 2>/dev/null | tail -n 1 > "$P/probe_pt_tempo.json"

# 3. Shared tempo map (rescaled to the spec bpm) -> piano_shared.mid, vocal_shared.mid, verse_bar_tempo.musicxml.
uv run --no-project --with miditoolkit --with numpy --with mido python "$HERE/shared_tempo.py" "$P"

# 4. Piano audio.
/home/newub/w/sfizz/build/clients/sfizz_render --sfz "/home/newub/w/salamander/sfz/Salamander Grand Piano V3.sfz" \
    --midi "$P/piano_shared.mid" --wav "$SPIKE/audio/piano.wav" -s 44100 > "$P/sfizz_render.log" 2>&1

# 5. Vocal through OpenUtau's own importers/phonemizer/renderer (headless harness).
dotnet build "$HERE/ou_headless/OuHeadless.csproj" -c Release --artifacts-path /home/newub/w/openutau/harness-artifacts > /dev/null
OU="dotnet /home/newub/w/openutau/harness-artifacts/bin/OuHeadless/release/OuHeadless.dll"
run() { local name=$1; shift; $OU "$@" --out-dir "$P/openutau" --name "$name" > "$P/openutau/$name.log" 2>&1; }
run vocal_xml_shared   --in "$P/verse.musicxml" --tempo-from "$P/vocal_shared.mid"
run vocal_midi_shared  --in "$P/vocal_shared.mid"
run vocal_xml_bartempo --in "$P/verse_bar_tempo.musicxml"
run vocal_xml_flat     --in "$P/verse.musicxml"
run alter_probe        --in "$P/verse_alter.musicxml" --no-render
run vocal_xml_shared_tuning50 --in "$P/verse.musicxml" --tempo-from "$P/vocal_shared.mid" --tuning 9:50
mv "$P"/openutau/*.wav "$SPIKE/audio/"

# 6. Checks (a)-(d) and the preview mix.
uv run --no-project --with librosa --with numpy --with soundfile python "$HERE/measure.py" "$SPIKE"
