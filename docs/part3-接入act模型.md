# 机械臂端到端 ACT 模型接入执行方案（Part 3.2）

> 本文档为纯工程执行方案，聚焦实现步骤、技术选型、接口规格、配置参数与验收标准；V1 训练与闭环评测结果记录见 [ACT V1 基线实验记录](part3-act基线实验记录.md)。

---

## 一、整体方法与技术选型

本阶段承接 3.1 已完成的 `data/arm_datasets/lab_b0/`（50 条成功轨迹，25 Hz，`320×240`，JSONL + 双视角 MP4），在 `policy_arm/` 下落地 **ACT（Action Chunking with Transformers）** 的数据加载、模型定义与训练流程。

| 项目 | 本项目采用方案 | 简明工程依据 |
| :--- | :--- | :--- |
| 模型实现 | 在 `policy_arm/model.py` 用纯 PyTorch 2.7 + `torchvision` 实现标准 ACT | 零新增依赖，不引入 `einops`、`h5py` 或旧版 DETR 代码耦合 |
| 预训练权重 | 第一阶段：ImageNet 预训练 `ResNet18` + 随机初始化 ACT；第二阶段：加载第一阶段 `best.pt` 增量微调 | 不强行迁移构型与自由度不兼容的第三方完整 ACT（如 6 维 SO-101） |
| 数据格式 | 直接读取 3.1 产出的 JSONL + 双视角 MP4，启动时解码缓存 | 不转 HDF5，避免引入 `h5py` 及维护双份数据 |
| 动作分块长度 | 默认 `chunk_size = 32`（可配 `25~50`） | 匹配 25 Hz 采样频率（约 1.28 s）与均长约 196 步的轨迹节奏 |
| 显存与规模 | `d_model=256, enc=4, dec=4, ffn=1024, latent_dim=32` + AMP 混合精度 | 适配 6 GB 级显存，兼顾训练速度与小样本防过拟合；保留升至 `512` 的参数 |
| 目录与产物 | `policy_arm/{dataset,model,train}.py`、`checkpoints/arm_<scene>/` | 与 `progect.md` 规范对齐，直接衔接 3.3 闭环评测 |

**两阶段推进路线**：
1. **第一阶段（当前落地）**：在 `lab_b0` 50 条固定挂钩 `H1` 数据上完成端到端训练，产出基线权重 `checkpoints/arm_lab_b0/best.pt`。
2. **第二阶段（后续扩展）**：新 3DGS 场景或多挂钩（`H1~H4`）数据就绪后，从第一阶段 `best.pt` 继续微调。

---

## 二、输入输出接口与数据规格

第一阶段（固定 `H1`）模型训练与闭环推理统一遵守以下接口契约：

| 类别 | 字段 / 变量 | 来源 | 形状 | 预处理与取值约定 |
| :--- | :--- | :--- | :--- | :--- |
| 正面图像 | `front_rgb` | `videos/episode_XXXXX_front.mp4` | `(3, 240, 320)` | 缩放至 `[0, 1]` 后按 ImageNet 均值/方差归一化 |
| 腕部图像 | `wrist_rgb` | `videos/episode_XXXXX_wrist.mp4` | `(3, 240, 320)` | 同上，提供夹爪-杯子近景画面 |
| 本体状态 | `state` | `jsonl` 的 `qpos` + `gripper` | `(8,)` | 7 维关节角（rad）+ 1 维夹爪实际位置；做 Z-score 标准化 |
| 动作块标签 | `action_chunk` | `jsonl` 中 `[t, t+K-1]` 的 `action` | `(32, 8)` | 未来 $K=32$ 步 7 维绝对目标关节角 + 1 维夹爪目标指令 `[0.0, 0.82]`；做 Z-score 标准化 |
| 填充掩码 | `is_pad` | 采样时按轨迹末帧自动生成 | `(32,)` (bool) | 超出轨迹长度的补齐步标为 `True`，不计入 L1 损失 |

**两条接口硬约束**：
- `cup_pose`、`phase`、`is_success` 仅用于采数与离线分析，**严禁进入模型输入**。
- 动作输出统一为**绝对目标关节角 + 夹爪目标指令**，直接对齐 `policy_arm/env.py` 的位置控制接口。

---

## 三、分步实施流程

按实际开发顺序分 **5 步**完成，每步先通过验收再进入下一步。

### 第一步：实现数据集加载与切分模块（`policy_arm/dataset.py`）

**实现内容**：
1. **轨迹级 8:2 划分**：扫描 `data/arm_datasets/<scene>/episode_*.jsonl`，用固定随机种子（默认 `seed=42`）按整条 Episode 切分为训练集（40 条）与验证集（10 条），结果写入 `checkpoints/arm_<scene>/split.json`（禁止按单帧随机切分以防相邻帧数据泄漏）。
2. **训练集统计量计算**：仅在训练集上统计 8 维 `state` 与 `action` 的均值和标准差，标准差下限裁剪为 `1e-2` 防止除零放大噪声，保存至 `checkpoints/arm_<scene>/norm_stats.json`。
3. **视频读取与增强**：默认启动时将双视角帧以 `uint8` 预解码缓存至内存（另提供 `--preload_videos false` 按轨迹缓存回退选项）；训练集仅施加温和亮度/对比度/饱和度色彩扰动，**严禁水平翻转**。
4. **动作块切片与尾部补齐**：任意时间步 $t$ 切片取 `[t, t+K-1]` 动作序列；超出末帧部分重复末帧补齐，并同步返回布尔掩码 `is_pad`。

**验收检查**：
- 单元测试读取 `data/arm_datasets/lab_b0/` 后，训练集与验证集 Episode ID 零重叠；
- 单条样本张量形状严格匹配 `front_rgb (3,240,320)`、`wrist_rgb (3,240,320)`、`state (8,)`、`action_chunk (32,8)`、`is_pad (32,)`，且全部数值有限（无 `NaN`/`Inf`）；
- 确认 `cup_pose` 未被读入模型特征字典，且 `norm_stats.json` 仅由训练集计算生成。

---

### 第二步：实现纯 PyTorch 版 ACT 模型（`policy_arm/model.py`）

**实现内容**：
1. **视觉特征提取器**：加载 ImageNet 预训练 `ResNet18`，去掉全局平均池化与分类头，截取 `layer4` 输出 `(B, 512, 8, 10)`；经 `1×1` 卷积映射到 `d_model`，叠加二维正弦位置编码与可学习相机视角嵌入（`front` / `wrist`），展平为每视角 `80` 个空间词元；双视角默认共享同一主干权重（可通过 `--share_backbone false` 切换）。
2. **CVAE 编码器（仅训练使用）**：输入 `[CLS]` + `state` + `action_chunk`（带一维位置编码与 `is_pad` 掩码），经 4 层 Transformer 编码后取 `[CLS]` 预测 `mu`、`logvar` 并采样 32 维潜变量 `z`。
3. **策略编解码器**：将两路视觉词元（160）+ 状态词元（1）+ 潜变量词元（1）拼成 `(B, 162, d_model)` 送入 4 层 Transformer Encoder；Decoder 使用 `K=32` 个可学习查询向量并行解码，经线性头输出 `(B, 32, 8)` 标准化动作块。
4. **训练 / 推理双入口与微调兼容**：
   - 训练前向 `forward(front, wrist, state, actions, is_pad)` 返回 `(pred_actions, mu, logvar)`；
   - 推理前向 `predict(front, wrist, state)` 停用 CVAE 编码器并固定 `z = 0`，直接返回 `(B, K, 8)`；
   - 提供权重适配加载函数（如 `load_pretrained_with_resized_state`），供第二阶段扩展状态维度时保留视觉、Transformer 与动作头权重，仅扩展状态输入投影层。

**验收检查**：
- 在 GPU 上执行随机批次前向测试：训练模式正常返回 `(B, 32, 8)`、`(B, 32)`、`(B, 32)` 且可完成一次反向传播；
- 推理模式在不传入真实动作的情况下正常输出 `(B, 32, 8)`；
- `batch_size=16` 开启 AMP 后峰值显存稳定低于 6 GB。

---

### 第三步：实现训练脚本与核心配置（`policy_arm/train.py`）

**损失函数**：采用 `Masked L1 + kl_weight * KL` 联合损失（仅在 `~is_pad` 有效步计算 L1 均值，默认 `kl_weight = 10.0`）。

**第一阶段默认超参数表**：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| 输入分辨率 | `240 × 320` | 对齐 3.1 视频分辨率 |
| 视觉骨干 | 预训练 `ResNet18`（双视角共享） | 分层低学习率微调 |
| `d_model` / `nhead` | `256` / `8` | 适配 6 GB 级显存，可参数调至 `512` |
| `enc_layers` / `dec_layers` | `4` / `4` | CVAE 编码器、策略编码器与解码器均为 4 层 |
| `dim_feedforward` | `1024` | 与 `d_model=256` 配套 |
| `latent_dim` / `kl_weight` | `32` / `10.0` | ACT 标准默认配置 |
| `chunk_size` ($K$) | `32` | 25 Hz 下约 1.28 s |
| `batch_size` | `16`（显存紧张降为 `8`） | 开启 AMP 混合精度训练 |
| 优化器与学习率 | `AdamW`，`lr=1e-4`，`backbone_lr=2e-5` | 权重衰减 `1e-4`，余弦退火，梯度裁剪 `max_norm=1.0` |
| `epochs` | `80`（建议范围 `60~80`） | 按全量帧遍历约对应 `30,000~40,000` 更新步（区别于原论文每轮单帧抽样的 2000 轮） |

**脚本职责**：
- 训练启动时固化保存 `config.json`、`split.json`、`norm_stats.json`；
- 每轮在验证集计算 Masked L1、KL 散度，并将预测动作反标准化后记录 **7 个关节物理误差（rad MAE）** 与 **夹爪物理误差（MAE）**，写入 `train_metrics.json`；
- 按验证集 Masked L1 最低保存 `best.pt`，每轮更新 `last.pt`，训练结束绘制 `loss_curve.png`；
- 预留 `--init_ckpt`（加载初始权重微调）与 `--resume`（断点续训）参数。

**验收检查**：
- 1 轮冒烟训练全程无报错、无显存溢出，且所有配置与统计文件完整落盘。

---

### 第四步：运行冒烟测试与第一阶段训练

**1. 冒烟验证（1 轮）**：
```bash
python policy_arm/train.py \
  --data_dir data/arm_datasets/lab_b0 \
  --out_dir checkpoints/arm_lab_b0_smoke \
  --chunk_size 32 --batch_size 16 --epochs 1
```

**2. 正式第一阶段训练（80 轮）**：
```bash
python policy_arm/train.py \
  --data_dir data/arm_datasets/lab_b0 \
  --out_dir checkpoints/arm_lab_b0 \
  --chunk_size 32 --batch_size 16 --epochs 80
```

**核心参数说明**：`--data_dir` 指定轨迹数据目录；`--out_dir` 指定权重与日志输出目录；`--chunk_size` 设定动作块步数；`--batch_size` 与 `--epochs` 控制显存占用与总更新步数。

**产出目录结构**：
```text
checkpoints/arm_lab_b0/
├── best.pt              # 验证集 Masked L1 最低的最优权重
├── last.pt              # 末轮权重
├── norm_stats.json      # 训练集 state/action 标准化统计量
├── split.json           # 训练 / 验证 Episode 划分清单
├── config.json          # 模型与训练超参快照
├── train_metrics.json   # 逐轮训练/验证 L1、KL 与物理单位 MAE
└── loss_curve.png       # 损失与物理误差收敛曲线
```

**验收检查**：
- 7 个文件齐全且 `best.pt` 可正常反序列化加载；
- `loss_curve.png` 显示训练与验证 Masked L1 同步平稳下降，KL 散度保持合理非零区间，关节（rad）与夹爪物理 MAE 收敛稳定；
- 离线验证达标后即可进入 3.3 闭环仿真测试（离线误差低仅是前提，最终效果以闭环挂杯成功率为准）。

---

### 第五步：衔接 3.3 闭环推理与第二阶段微调

**1. 面向 3.3 闭环部署（`policy_arm/runner.py`）**：
- 启动时加载 `best.pt`、`config.json` 与 `norm_stats.json`；
- 单步执行链路：`双视角归一化 + state 标准化` → `ACTPolicy.predict (z=0)` → `动作反标准化` → `按 policy_arm/env.py 限幅至 [JOINT_LO, JOINT_HI] 与 [0.0, 0.82]`；
- 闭环执行提供两种可切换模式：默认**分段重规划**（每次预测 32 步执行前 `m=8` 或 `16` 步后重规划），可选**时间集成**（每步推理并对历史重叠预测指数加权平均，默认衰减系数 `k=0.01`）。

**2. 面向第二阶段扩展（新 3DGS 场景 / 多挂钩 `H1~H4`）**：
- **新场景微调**：用 `policy_arm/auto_collect.py` 在新场景补采数据后，通过 `--init_ckpt checkpoints/arm_lab_b0/best.pt` 降低学习率合并微调；
- **多挂钩扩展**：读取每帧已预留的 `target_hook_id` 字段，在 8 维状态后拼接挂钩条件向量，调用 `load_pretrained_with_resized_state` 复用第一阶段主干权重并混合保留原 `H1` 轨迹训练。
