#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PWD/.venv/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.runtime-cache"
export MPLCONFIGDIR="$PWD/.runtime-cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$PWD/.runtime-cache/torch_extensions"
export MAX_JOBS="${MAX_JOBS:-4}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
mkdir -p "$XDG_CACHE_HOME"
lab_config="${LAB_CONFIG:-configs/go2_lab.json}"
if [[ -z "${LAB_CONFIG:-}" && -f demo/navigation/configs/go2_lab_video_only.json ]]; then
    lab_config="configs/go2_lab_video_only.json"
elif [[ -z "${LAB_CONFIG:-}" && -f demo/navigation/configs/go2_lab_video.json ]]; then
    lab_config="configs/go2_lab_video.json"
fi
exec .venv/bin/python demo/navigation/robot_locomotion.py --config "$lab_config" "$@"
