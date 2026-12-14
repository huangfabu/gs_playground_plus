#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export LD_LIBRARY_PATH="/usr/local/cuda/lib64:"
if [[ -f /etc/profile.d/cuda.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/cuda.sh
fi

export PATH="$PWD/.venv/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.runtime-cache"
export MPLCONFIGDIR="$PWD/.runtime-cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$PWD/.runtime-cache/torch_extensions"
export MAX_JOBS="${MAX_JOBS:-4}"
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    detected_cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    export TORCH_CUDA_ARCH_LIST="${detected_cc:-8.6}"
fi
mkdir -p "$XDG_CACHE_HOME"

if [[ -n "${LAB_CONFIG:-}" ]]; then
    lab_config="$LAB_CONFIG"
elif [[ -f demo/navigation/configs/go2_lab_b0.json ]]; then
    lab_config="configs/go2_lab_b0.json"
elif [[ -f demo/navigation/configs/go2_lab_video_only.json ]]; then
    lab_config="configs/go2_lab_video_only.json"
else
    lab_config="configs/go2_lab.json"
fi

echo "Using scene config: $lab_config"
echo "Open in browser once ready: http://127.0.0.1:8765"
exec .venv/bin/python tools/interactive_web_sim.py --config "$lab_config" "$@"
