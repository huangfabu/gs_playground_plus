# 用视频重建场景并启动仿真

把同一个场景的 `.mp4` 视频放进项目根目录的 **`scene_videos/`**，然后在项目目录打开终端，运行这一条命令。

```bash
bash start_scene.sh
```

脚本会检查并补齐项目依赖，从视频提取照片、恢复三维场景、训练高斯模型、生成碰撞体和场景 XML，再验证并打开仿真窗口。整个流程只使用视频和项目自带的机器人资产。

脚本会读取视频帧的实际尺寸，按视频和分辨率分别估计相机内参，再跨视频匹配同一场景。每段视频的抽帧数和主模型注册帧数记录在 `reconstruction_video_only/sfm_report.json`。

第一次运行或更换了视频时，需要重新重建和训练。终端会显示当前进度。换场景时，请先把旧视频移出 `scene_videos/`。

知道拍摄时镜头离地的大致高度，可以在命令里填入米数。例如，镜头距地约 1.7 米时运行：

```bash
bash start_scene.sh --camera-height 1.7
```

高度默认是 1.6 米。视频、拍摄高度和训练设置都相同时会复用模型。只改高度时，脚本会复用相机数据，重新计算尺度、训练高斯并生成碰撞体。

换场景时可以在同一条命令里组合参数。例如，读取另一个视频目录、缩短训练，并使用 15 厘米的碰撞盒：

```bash
bash start_scene.sh --video-dir hall_videos --camera-height 1.7 \
  --steps 12000 --cap 250000 --collision-cell 0.15
```

| 想调整什么 | 参数（括号内为默认值） |
| --- | --- |
| 视频与抽帧 | `--video-dir`（`scene_videos`）、`--camera-height`（1.6 米）、`--sample-fps`（2 帧/秒上限） |
| 相机求解 | `--sfm-width`（1280 像素最大边）、`--sfm-features`（4096）、`--sfm-threads`（8） |
| 障碍几何重建 | `--stereo-width`（800 像素）、`--max-depth`（8 米）、`--scene-radius`（水平各方向 7 米）、`--scene-height`（3.2 米） |
| 高斯训练 | `--steps`（30000）、`--cap`（450000）、`--train-width`（1280 像素上限） |
| 碰撞和出生点 | `--collision-cell`（0.12 米）、`--collision-min-points`（3）、`--collision-min-height`（0.16 米）、`--collision-max-height`（2.5 米）、`--spawn-clearance`（0.5 米） |
| 显示与运行 | `--render-width` / `--render-height`（960 × 540）、`--cpu-threads`（6）、`--max-jobs`（4）、`--no-launch`（检查完成后不打开窗口） |

常用默认值集中在 `start_scene.sh` 顶部，也可运行 `bash start_scene.sh --help` 查看。只改碰撞或显示参数会直接重新打包，沿用已有的相机数据和高斯模型。再次运行时，请带上希望继续使用的参数。

运行环境为 Linux 和支持 CUDA 的 NVIDIA 显卡。首次安装依赖需要联网和 CUDA 编译工具。

窗口打开后，按 **W/A/S/D** 控制机器人，按 **N** 切换单视角与三视角（全局大图、右上狗头相机、右下跟随相机），按 **B** 恢复全局相机，按 **Esc** 退出。模型、场景 XML 和碰撞体在 [场景输出目录](demo/navigation/lab_video_only_scene/) 中。

场景尺寸根据输入的拍摄高度估算。碰撞体是从视频重建的近似形状，建议拍摄时多覆盖地面、家具边缘和桌底。

**机械臂示例**　在已有重建场景中运行 `bash start_arm_scene.sh`，可将 Franka 机械臂挂牙刷杯的记录轨迹导出为 [全景、操作近景和腕部相机同步视频](validation/arm_scene/hang_cup.mp4)。杯子和杯架使用示例自带的资产，机械臂关节和杯子的运动均来自记录轨迹。

本项目基于 [GS-Playground](https://github.com/discoverse-dev/gs_playground)。

GitHub 仓库仅保存代码、配置和机器人网格等资源，不包含模型权重（含 `demo/navigation/policies/*.onnx`）、高斯点云（`*.ply`）、输入/输出视频、训练目录、验证截图或本地依赖缓存。克隆后需自行准备 `scene_videos/` 中的输入视频；机器人策略权重和示例高斯资产需从原项目获取并放回相同路径。新场景的高斯模型和碰撞体可通过上述重建流程生成。
