# Environment for running the OpenUtau headless harness directly (same as scripts/music_symbolic/build.py child_env,
# with the Awata voicebank data dir used by exp_output/final_v3/scripts/build_guide.sh).
export CUDA_VISIBLE_DEVICES="" DOTNET_ROOT=/home/newub/w/dotnet/sdk DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
export XDG_DATA_HOME=/home/newub/w/openutau/xdg-data-cand XDG_CACHE_HOME=/home/newub/w/openutau/xdg-cache
export OU_XDG_DATA=/home/newub/w/openutau/xdg-data-cand
export PATH=/home/newub/w/dotnet/sdk:$PATH
# guide_singers_ru: CPU only, low priority (the electro-swing run has the GPU and priority)
export CUDA_VISIBLE_DEVICES=""
