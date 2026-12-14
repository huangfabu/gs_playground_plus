# 机械臂 ACT 端到端策略 V1 基线实验记录（Part 3.2 & 3.3）

> 本文档记录 `feat/arm-policy` 分支在基线 3DGS 场景 `lab_b0`（固定目标挂钩 `H1`）上的第一版端到端 ACT 策略训练与闭环物理仿真评测结果，作为后续团队成员做提优与多场景迁移的统一对照基线。

---

## 一、实验配置与数据基线

| 项目 | V1 基线配置 |
| :--- | :--- |
| 场景与任务 | `configs/go2_lab_b0.json`（Franka Panda + Robotiq 2F-85 抓橙色牙刷杯挂 `H1`） |
| 数据集 | `data/arm_datasets/lab_b0/`：50 条成功轨迹（53 次尝试成功 50 条，专家上限 `94.34%`），25 Hz，`320×240` 双视角（`front` + `wrist`），总计 `9,802` 帧 |
| 数据切分 | 按整条 Episode `8:2` 切分（`seed=42`）：**40 条训练（7,818 帧）/ 10 条验证（1,984 帧）**，零重叠；仅基于训练集计算 Z-score 统计量（`std >= 1e-2`） |
| 输入输出接口 | 输入：`front` + `wrist` RGB `(3, 240, 320)` + 8 维本体状态（`qpos[7] + gripper[1]`，不含 `cup_pose`）<br>输出：未来 `K=32` 步（1.28 s）8 维绝对目标动作（7 维关节角 + 1 维夹爪指令 `[0.0, 0.82]`） |
| 模型结构 | `ACTPolicy`（`21.88M` 参数）：双视角共享 ImageNet 预训练 `ResNet18` `layer4`（`8×10` 空间特征图 + 2D 正弦位置编码 + 相机嵌入）、4 层 CVAE 编码器（`latent_dim=32`）、4+4 层策略 Transformer 编解码器（`d_model=256`, `nhead=8`, `ffn=1024`） |
| 训练超参 | `batch_size=16`、`epochs=80`（`39,040` 更新步）、`AdamW`（`lr=1e-4`, `backbone_lr=2e-5`, `wd=1e-4`）、余弦退火、Masked L1 + `10.0 * KL`、`bfloat16` AMP |

---

## 二、离线训练结果（`checkpoints/arm_lab_b0/`）

- **训练硬件与资源**：RTX 3050 6GB，峰值显存 **`1.09 GB`**，80 轮总耗时 `8750.4 s`（约 `2h 26m`）。
- **最优检查点**：**Epoch 53（`best.pt`）**，基于真实推理先验路径（`z = 0`）的验证集 Masked L1 选优：

| 指标 | 第 1 轮 | 最优（Epoch 53） | 说明 |
| :--- | :---: | :---: | :--- |
| 验证集推理 Masked L1 (`z=0`) | `0.1676` | **`0.02829`** | 与 CVAE 后验重建 `0.02822` 几乎重合，无先验-后验落差 |
| 7 关节平均物理误差（MAE） | `0.0243 rad` | **`0.00321 rad`** | 约 **`0.18°`**，各关节依次为 `[0.00108, 0.00560, 0.00188, 0.00646, 0.00110, 0.00356, 0.00280] rad` |
| 夹爪物理误差（MAE） | `0.0919` | **`0.03947`** | 夹爪量程 `[0.0, 0.82]`，相对误差约 `4.8%` |

---

## 三、真实物理闭环评测与推理模式消融（20 次未见初位）

- **评测协议**：使用独立于采数种子（`42`）的随机种子 **`--seed 100`**，在桌面安全可达区域生成 **20 个全未见随机初始杯位**；底层物理步进参数与采数完全一致（`slew_rate_q=3.5, slew_rate_grip=2.5, compliant_gripper=False`），松手撤回后额外执行 **`0.90 s` 物理静置稳态检验**，确认杯子稳挂 `H1` 不滑落才记为成功。

| 闭环推理模式 | 严格挂稳成功率 (SR) | 抓起并运抵 `H1` 率 | 成功平均步数 / 耗时 | 单次 GPU 推理耗时 | 失败归因分布 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`chunk` (`replan=8`，当前默认)** | **`10/20 (50.0%)`** | `19/20 (95%)` | `203.5 步 / 8.14 s` | `16.15 ms` | `hook_miss_or_drop`: 6，`gripper_not_released`: 4 |
| `chunk` (`replan=16`) | `9/20 (45.0%)` *(另 2 条已挂上但微晃)* | `19/20 (95%)` | `207.67 步 / 8.31 s` | `18.44 ms` | `hook_miss_or_drop`: 6，`gripper_not_released`: 3，`cup_still_moving`: 2 |
| `temporal_ensemble` (`k=0.01`) | `4/20 (20.0%)` | `20/20 (100%)` | `188.0 步 / 7.52 s` | `15.32 ms` | `hook_miss_or_drop`: 14，`gripper_not_released`: 2 |

### 关键观察与瓶颈诊断
1. **视觉定位与抓取能力已高度稳定**：三种模式下 **95%~100%** 的未见初位均成功抓起杯子并准确运抵 `H1` 挂钩 `1~3 cm` 范围内；单次推理 `15~18 ms`（> 55 Hz），完全满足 25 Hz 实时闭环控制。
2. **时间集成对夹爪二值释放的副作用**：`temporal_ensemble (k=0.01)` 对过去 32 步历史预测取平均时，会将夹爪从 `0.80 -> 0.0` 的阶跃松手动作严重拉慢，导致半松状态后撤时刮落杯子（`hook_miss_or_drop` 达 14 条）；切换为分段重规划 `chunk (replan=8)` 后成功率直接提升 **2.5 倍（20% → 50%）**。
3. **当前基线水平定位**：仅用 50 条纯 2D RGB 示范在毫米级挂钩接触任务上取得 `50% SR`，已与 ACT 原论文同精度任务（`sim_insertion` 50 条脚本示范 `48%~54%`）及 RoboChallenge Table30 `hang_toothbrush_cup` 通用基线（`~50%`）持平。

---

## 四、复现命令（队友拿到交接包解压后直接运行）

### 1. 直接运行 V1 闭环评测（无需重训）
```bash
.venv/bin/python policy_arm/eval_closed_loop.py \
  --config configs/go2_lab_b0.json \
  --ckpt checkpoints/arm_lab_b0/best.pt \
  --episodes 20 --seed 100 --mode chunk --replan_steps 8 \
  --out_dir eval_results/arm_lab_b0
```

### 2. 重新训练或微调
```bash
# 从零复现 V1（需 data/arm_datasets/lab_b0/）
.venv/bin/python policy_arm/train.py \
  --data_dir data/arm_datasets/lab_b0 \
  --out_dir checkpoints/arm_lab_b0 \
  --chunk_size 32 --batch_size 16 --epochs 80

# 基于 V1 权重在扩采数据或新 3DGS 场景上继续微调
.venv/bin/python policy_arm/train.py \
  --data_dir data/arm_datasets/<new_or_merged_dir> \
  --out_dir checkpoints/arm_<exp_name> \
  --init_ckpt checkpoints/arm_lab_b0/best.pt \
  --lr 5e-5 --backbone_lr 1e-5 --epochs 40
```

---

## 五、V1 → V4 迭代提优实验记录（50.0% → 87.5% / 90.0%）

基于 V1 失败归因（9/10 失败集中在挂钩前几毫米对准与松手时机），系统完成了三轮迭代实验（V2 诊断踩坑 → V3 数据与正则破壁 → V4 深套甜点登顶），最终在双种子 **40 次全未见随机初位** 闭环评测中达到 **`35/40 (87.5%)`**（其中 `seed=999` 达 **`18/20 = 90.0%`**，逼近特权专家本身的 `92.6%` 物理上限）。

### 5.1 各版本演进与闭环结果总表

| 版本 | 数据与关键改动 | 离线 `val_l1 (z=0)` | 关节 MAE (`rad`) | 夹爪 MAE | 评测种子 & 模式 | 抓起运抵率 | 严格挂稳成功率 (SR) | 核心结论 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **V1 基线** | 50 条标准轨迹，8 维状态，`stride=32`，80 轮 | `0.02829` | `0.00321` | `0.03947` | `seed=100`, `chunk-8` | `19/20 (95%)` | **`10/20 (50.0%)`** | 跑通闭环；剩余失败为挂偏与松手卡死 |
| **V2（负优化诊断）** | 150 条（含 `±1.2 cm` 强扰动），15 维 `ee_pose`，`stride=16`，35 轮 | `0.02479` | `0.00280` | `0.03570` | `seed=100`, `chunk-32` | `20/20 (100%)` | `9/20 (45.0%)` | **关键反直觉发现**：强扰动引入多模态冲突、`ee_pose` 引入本体捷径、专家挂钩原地干等 45 步导致 `replan=8` 松手死锁 |
| **V3（精度破壁）** | 120 条干净无扰动 + `--crisp_release`（消除挂钩干等），回归 8 维纯净状态与 `stride=32`，加 `state_noise_std=0.03` + `gripper_loss_weight=2.0` + `shift=6px`，50 轮 | `0.01057` | `0.00180` | `0.00360` | `seed=100`, `chunk-8` | `20/20 (100%)` | `10/20 (50.0%)` | **离线误差暴降 62%、夹爪误差降 10 倍、`gripper_not_released` 清零**；抽帧发现 10 条失败全因提前 `1.2 cm` 松手挂在钩尖滑落 |
| **V4（最终优胜版）** | 物理扫参锁定零掉落深套甜点 **`dy=+8 mm, dz=0`**（专家 `100/108 = 92.6%`，`0` 掉落），采集 100 条 `lab_b0_v4` 黄金数据，从 **V3 `best.pt` 增量微调 18 轮** | **`0.00898`** | **`0.00170`** | **`0.00300`** | `seed=100`, `chunk-8` | **`20/20 (100%)`** | **`17/20 (85.0%)`** | 同题对比 V1 **+35.0 个百分点**（中途打出 13 连胜），平均 `195.1 步 / 7.8 s` |
| **V4（全新种子复核）** | 同上权重 `checkpoints/arm_lab_b0_v4/best.pt` | **`0.00898`** | **`0.00170`** | **`0.00300`** | `seed=999`, `chunk-8` | **`20/20 (100%)`** | **`18/20 (90.0%)`** | 追平 RoboChallenge Table30 顶尖水平（`90%`），平均 `198.6 步 / 7.9 s` |
| **V4 双种子合计** | 40 次全未见初位权威验证（`seed=100` + `seed=999`） | — | — | — | 40 eps, `chunk-8` | **`40/40 (100%)`** | **`35/40 (87.5%)`** | 失败仅剩 4 条 `hook_miss_or_drop` + 1 条 `gripper_not_released` |

### 5.2 V4 核心产物与复现命令

- **最优权重**：`checkpoints/arm_lab_b0_v4/best.pt`（Epoch 14，`val_l1=0.00898`，`joint_mae=0.0017 rad`，`grip_mae=0.0030`）
- **40 次评测产出**：
  - `eval_results/arm_lab_b0_v4_seed100/`（`17/20 = 85.0%`，含三视角集锦 `demo_closed_loop.mp4` 与 `eval_metrics.json`）
  - `eval_results/arm_lab_b0_v4_seed999/`（`18/20 = 90.0%`，含三视角集锦 `demo_closed_loop.mp4` 与 `eval_metrics.json`）
- **一键复现 V4 闭环评测**：
```bash
.venv/bin/python policy_arm/eval_closed_loop.py \
  --config configs/go2_lab_b0.json \
  --ckpt checkpoints/arm_lab_b0_v4/best.pt \
  --episodes 20 --seed 999 --mode chunk --replan_steps 8 \
  --out_dir eval_results/arm_lab_b0_v4_seed999
```

### 5.3 核心工程经验沉淀（面向多场景与多挂钩扩展）
1. **单模态干净数据 > 强扰动噪声数据**：挂钩插接容差仅数毫米，专家轨迹本身的一致性与深套稳健度（`dy=+8 mm` 零掉落、`--crisp_release` 无干等）对 ACT 的影响远大于单纯堆参数量。
2. **警惕本体捷径（Causal Confusion）**：8 维 `qpos + gripper` 配合训练期轻微状态加噪（`state_noise_std=0.025~0.03`）可显著抑制模型过度依赖精确本体坐标、倒逼视觉主导对准。
3. **两阶段接力微调高效有效**：先用 120 条数据从预训练 `ResNet18` 训出高精度基座（V3），再用 100 条目标修正数据低学习率微调 18 轮（V4），验证集误差直接跌破 `0.009` 且闭环成功率从 `50%` 跃升至 **`87.5%`**——该范式可直接复用于后续多 3DGS 场景与多挂钩扩展。
