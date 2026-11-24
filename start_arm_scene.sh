#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$PWD/.runtime-cache/torch_extensions"
export MAX_JOBS=4
exec .venv/bin/python demo/live_demo/replay_scene.py
