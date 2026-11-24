#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

launch=true
# 可在这里修改默认值，也可用同名命令行参数覆盖（下划线改为连字符）。
video_dir=scene_videos  # 视频文件夹
camera_height=1.6  # 拍摄高度（米）
sample_fps=2  # 每秒最多选取的关键帧
sfm_width=1280  # 相机求解图像最大边
sfm_features=4096  # 每张图的特征数上限
sfm_threads=8  # 相机求解 CPU 线程
stereo_width=800  # 立体匹配图像宽度
max_depth=8  # 立体匹配最大深度（米）
scene_radius=7  # 水平重建范围（原点两侧，米）
scene_height=3.2  # 垂直重建上限（米）
steps=30000  # 训练步数
cap=450000  # 高斯数量上限
train_width=1280  # 训练图像最大宽度
collision_cell=0.12  # 碰撞盒边长（米）
collision_min_points=3  # 碰撞盒所需最少点数
collision_min_height=0.16  # 障碍物最低高度（米）
collision_max_height=2.5  # 障碍物最高高度（米）
spawn_clearance=0.5  # 机器人出生净空（米）
render_width=960  # 窗口渲染宽度
render_height=540  # 窗口渲染高度
cpu_threads=6  # 通用 CPU 线程
max_jobs=4  # CUDA 并行编译任务数

while (( $# )); do
    case "$1" in
        --no-launch)
            launch=false
            shift
            ;;
        --help|-h)
            cat <<'HELP'
用法：bash start_scene.sh [选项] [-- 仿真参数]
  --video-dir  视频文件夹，默认 scene_videos
  --camera-height  拍摄高度（米），默认 1.6
  --sample-fps  每秒最多选取的关键帧，默认 2
  --sfm-width  相机求解图像最大边，默认 1280
  --sfm-features  每张图的特征数上限，默认 4096
  --sfm-threads  相机求解 CPU 线程，默认 8
  --stereo-width  立体匹配图像宽度，默认 800
  --max-depth  立体匹配最大深度（米），默认 8
  --scene-radius  水平重建范围（原点两侧，米），默认 7
  --scene-height  垂直重建上限（米），默认 3.2
  --steps  训练步数，默认 30000
  --cap  高斯数量上限，默认 450000
  --train-width  训练图像最大宽度，默认 1280
  --collision-cell  碰撞盒边长（米），默认 0.12
  --collision-min-points  碰撞盒所需最少点数，默认 3
  --collision-min-height  障碍物最低高度（米），默认 0.16
  --collision-max-height  障碍物最高高度（米），默认 2.5
  --spawn-clearance  机器人出生净空（米），默认 0.5
  --render-width  窗口渲染宽度，默认 960
  --render-height  窗口渲染高度，默认 540
  --cpu-threads  通用 CPU 线程，默认 6
  --max-jobs  CUDA 并行编译任务数，默认 4
  --no-launch  仅生成并验证
HELP
            exit 0
            ;;
        --)
            shift
            break
            ;;
        --video-dir|--camera-height|--sample-fps|--sfm-width|--sfm-features|--sfm-threads|--stereo-width|--max-depth|--scene-radius|--scene-height|--steps|--cap|--train-width|--collision-cell|--collision-min-points|--collision-min-height|--collision-max-height|--spawn-clearance|--render-width|--render-height|--cpu-threads|--max-jobs)
            if (( $# < 2 )) || [[ $2 == --* ]]; then
                echo "$1 缺少参数值。" >&2
                exit 2
            fi
            name=${1#--}
            printf -v "${name//-/_}" '%s' "$2"
            shift 2
            ;;
        *) break ;;
    esac
done

if ! python3 - \
    camera_height="$camera_height" \
    sample_fps="$sample_fps" \
    sfm_width="$sfm_width" \
    sfm_features="$sfm_features" \
    sfm_threads="$sfm_threads" \
    stereo_width="$stereo_width" \
    max_depth="$max_depth" \
    scene_radius="$scene_radius" \
    scene_height="$scene_height" \
    steps="$steps" \
    cap="$cap" \
    train_width="$train_width" \
    collision_cell="$collision_cell" \
    collision_min_points="$collision_min_points" \
    collision_min_height="$collision_min_height" \
    collision_max_height="$collision_max_height" \
    spawn_clearance="$spawn_clearance" \
    render_width="$render_width" \
    render_height="$render_height" \
    cpu_threads="$cpu_threads" \
    max_jobs="$max_jobs" \
    <<'PYVALIDATE'
import math
import sys

minimums = {"sfm_width": 64, "stereo_width": 256, "train_width": 64, "steps": 3000, "cap": 1}
decimal = {"camera_height", "sample_fps", "max_depth", "scene_radius", "scene_height",
           "collision_cell", "collision_min_height", "collision_max_height", "spawn_clearance"}
values = dict(arg.split("=", 1) for arg in sys.argv[1:])
for item in sys.argv[1:]:
    name, value = item.split("=", 1)
    option = "--" + name.replace("_", "-")
    if name in decimal:
        try:
            number = float(value)
            valid = math.isfinite(number) and number > 0
        except ValueError:
            valid = False
        if not valid:
            sys.exit(f"{option} 必须是大于 0 的有限数字")
    else:
        minimum = minimums.get(name, 1)
        if not (value.isascii() and value.isdecimal() and not value.startswith("0") and int(value) >= minimum):
            sys.exit(f"{option} 必须是不小于 {minimum} 的整数")
if float(values["collision_min_height"]) >= float(values["collision_max_height"]):
    sys.exit("--collision-max-height 必须大于 --collision-min-height")
PYVALIDATE
then
    exit 2
fi

workspace=reconstruction_video_only
trained="$workspace/trained"
python=.venv/bin/python
mkdir -p -- "$video_dir" .runtime-cache
shopt -s nullglob
videos=("$video_dir"/*.mp4)
if (( ${#videos[@]} == 0 )); then
    echo "请先把同一场景的 .mp4 视频放进 $video_dir/。" >&2
    exit 1
fi

exec 9>.runtime-cache/lab-build.lock
if ! flock -n 9; then
    echo '已有一个视频重建任务正在运行。' >&2
    exit 1
fi

export PATH="$PWD/.venv/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.runtime-cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export MAX_JOBS="$max_jobs"
export OMP_NUM_THREADS="$cpu_threads"
export PYTHONUNBUFFERED=1
trap 'echo "流程在第 $LINENO 行停止。请查看上方报错，或查看对应阶段日志，修正后重新运行。" >&2' ERR

ensure_uv() {
    if [[ -x .bootstrap/bin/uv ]]; then
        uv="$PWD/.bootstrap/bin/uv"
    elif command -v uv >/dev/null; then
        uv=$(command -v uv)
    else
        python3 -m venv .bootstrap
        .bootstrap/bin/python -m pip install uv
        uv="$PWD/.bootstrap/bin/uv"
    fi
}

replace_workspace() {
    if [[ -e $workspace ]]; then
        local backup
        backup=$(mktemp -d reconstruction_video_only_backup.XXXXXX)
        mv -- "$workspace" "$backup/"
        echo "旧训练数据已备份至 $backup/"
    fi
    mv -- "$1" "$workspace"
}

echo '[1/7] 检查项目环境'
if ! [[ -x $python ]] || ! "$python" -c 'import torch, motrixsim, gsplat, gaussian_renderer' 2>/dev/null; then
    ensure_uv
    "$uv" sync --frozen --cache-dir .uv-cache
fi
"$python" -c 'import torch; import sys; sys.exit(0 if torch.cuda.is_available() else "CUDA 不可用，请检查 NVIDIA 驱动和 GPU。")'

if ! "$python" -c 'import cv2, open3d, pycolmap, fused_ssim' 2>/dev/null; then
    ensure_uv
    "$uv" --cache-dir .uv-cache pip install --python "$python" \
        -r tools/requirements_reconstruction.txt --index-url https://pypi.org/simple
    if ! "$python" -c 'import fused_ssim' 2>/dev/null; then
        revision=a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38
        source_dir=tools/fused-ssim
        if [[ ! -e "$source_dir" ]]; then
            git clone https://github.com/rahul-goel/fused-ssim.git "$source_dir"
        fi
        if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
            git -C "$source_dir" checkout --detach "$revision"
        fi
        "$uv" --cache-dir .uv-cache pip install --python "$python" \
            --no-build-isolation --no-deps "./$source_dir"
    fi
fi

# Older workspaces have no settings files and were built with the original defaults.
settings_match() {
    local file=$1 previous_defaults=$2 current=$3
    if [[ -f $file ]]; then
        [[ $(<"$file") == "$current" ]]
    else
        [[ $previous_defaults == "$current" ]]
    fi
}

sfm_settings="per-video-size-v2 $sample_fps $sfm_width $sfm_features"
geometry_settings="$stereo_width $max_depth $scene_radius $scene_height"
training_settings="$steps $cap $train_width"

echo '[2/7] 从视频提取照片并恢复相机位置'
if ! settings_match "$workspace/sfm.settings" "2 1280 4096" "$sfm_settings" ||
    ! "$python" - "$workspace" "${videos[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

workspace = Path(sys.argv[1])
sparse = workspace / 'dataset/sparse'
try:
    records = json.loads((workspace / 'frames_manifest.json').read_text())
    expected = {record['video']: record['sha256'] for record in records}
except (FileNotFoundError, ValueError, KeyError, TypeError):
    sys.exit(1)
if not all((sparse / name).is_file() for name in ('cameras.bin', 'images.bin', 'points3D.bin')):
    sys.exit(1)
actual = {}
for filename in sys.argv[2:]:
    path = Path(filename)
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    actual[path.name] = digest.hexdigest()
sys.exit(0 if actual == expected else 1)
PY
then
    stage=$(mktemp -d .runtime-cache/lab-sfm.XXXXXX)
    echo "相机重建日志：$stage/sfm.log"
    "$python" tools/reconstruct_lab_sfm.py --workspace "$stage" --video-dir "$video_dir" \
        --sample-fps "$sample_fps" --sfm-width "$sfm_width" --sfm-features "$sfm_features" \
        --sfm-threads "$sfm_threads" 2>&1 | tee "$stage/sfm.log"
    printf '%s\n' "$sfm_settings" > "$stage/sfm.settings"
    replace_workspace "$stage"
else
    echo '视频未变，复用已有相机重建。'
fi

echo '[3/7] 确定地面和尺寸，恢复障碍形状'
echo "采用拍摄高度 $camera_height 米。"
if [[ -e "$workspace/world_transform.json" || -d "$trained" || -e "$workspace/dense_support.npz" ]] &&
    ! "$python" - "$workspace/world_transform.json" "$camera_height" <<'PY'
import json
from pathlib import Path
import sys

try:
    transform = json.loads(Path(sys.argv[1]).read_text())
    cached_height = float(transform['assumed_median_camera_height_m'])
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
sys.exit(0 if cached_height == float(sys.argv[2]) else 1)
PY
then
    echo '尺度需要重新计算。复用相机数据，重新生成几何并训练高斯。'
    stage=$(mktemp -d .runtime-cache/scene-rescale.XXXXXX)
    cp -a --reflink=auto -- "$workspace/dataset" "$workspace/frames_manifest.json" "$stage/"
    if [[ -f "$workspace/sfm.settings" ]]; then
        cp -- "$workspace/sfm.settings" "$stage/"
    fi
    replace_workspace "$stage"
fi
if [[ ! -s "$workspace/world_transform.json" ]]; then
    "$python" tools/prepare_video_only.py --camera-height "$camera_height"
fi
if ! settings_match "$workspace/geometry.settings" "800 8 7 3.2" "$geometry_settings"; then
    # A missing report tells the next run to finish rebuilding after an interruption.
    if [[ -f "$workspace/geometry_report.json" ]]; then
        mv -- "$workspace/geometry_report.json" "$workspace/geometry_report.previous.json"
    fi
fi
if [[ ! -s "$workspace/geometry_report.json" || ! -s "$workspace/dense_support.npz" ]]; then
    printf '%s\n' "$geometry_settings" > "$workspace/geometry.settings"
    "$python" tools/reconstruct_video_geometry.py --stereo-width "$stereo_width" --max-depth "$max_depth" \
        --scene-radius "$scene_radius" --scene-height "$scene_height" 2>&1 | tee "$workspace/geometry.log"
fi

echo '[4/7] 训练高斯画面'
if [[ -d $trained ]] && ! settings_match "$workspace/training.settings" "30000 450000 1280" "$training_settings"; then
    backup=$(mktemp -d "$workspace/trained_backup.XXXXXX")
    mv -- "$trained" "$backup/"
    echo "上一套训练结果已备份至 $backup/"
fi
printf '%s\n' "$training_settings" > "$workspace/training.settings"
if [[ ! -s "$trained/point_cloud_$steps.ply" || ! -s "$trained/metrics_$steps.json" ]]; then
    resume=()
    for checkpoint in 22000 15000 7000 1000; do
        if (( checkpoint < steps )) && [[ -s "$trained/checkpoint_$checkpoint.pt" && -s "$trained/metrics_$checkpoint.json" ]]; then
            resume=(--resume "$trained/checkpoint_$checkpoint.pt")
            break
        fi
    done
    "$python" tools/train_lab_video.py --workspace "$workspace" --steps "$steps" --cap "$cap" --train-width "$train_width" \
        "${resume[@]}" 2>&1 | tee "$workspace/training.log"
else
    echo '复用已有高斯模型。'
fi

echo '[5/7] 生成场景 XML 和碰撞体'
"$python" tools/package_video_only.py --step "$steps" --collision-cell "$collision_cell" \
    --collision-min-points "$collision_min_points" --collision-min-height "$collision_min_height" \
    --collision-max-height "$collision_max_height" --spawn-clearance "$spawn_clearance" --render-width "$render_width" --render-height "$render_height"

echo '[6/7] 检查站立、行走、渲染和碰撞'
"$python" tools/validate_lab.py --config go2_lab_video_only.json --output validation/video_only --walk \
    2>&1 | tee "$workspace/validation.log"
"$python" tools/validate_video_collision.py

echo '[7/7] 场景已就绪'
if $launch; then
    export LAB_CONFIG=configs/go2_lab_video_only.json
    exec ./start_lab.sh "$@" 9>&-
fi
