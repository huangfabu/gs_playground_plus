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

## 五、后续提优方向（冲击 75%~85%+）

结合本次失败归因（9/10 失败集中在挂钩前几毫米对准与松手时机），后续提优按投入产出比排序如下：
1. **推理期控制解耦（零重训）**：在 `policy_arm/runner.py` 中对 7 维关节与第 8 维夹爪分离后处理（关节平滑 + 夹爪瞬时迟滞二值化），并对 `replan_steps ∈ {4, 6, 8, 10}` 做扫参验证。
2. **数据扩采与挂前微扰动纠偏**：用 `policy_arm/auto_collect.py --start_index 50` 将数据集从 50 条扩充到 **120~150 条**，并在 `pre_hang` 阶段注入 `±1.0~1.5 cm` 微小扰动让专家演示闭环纠偏插钩。
3. **视觉空间精度与深度视差补强**：将 `ResNet18` 特征图由 `layer4`（`8×10`）提升至 `layer3`（`15×20`）或去掉 `layer4` 最后下采样步长；可选引入第 3 路 `overview` 侧视视角消除单目挂钩前后深度盲区。
4. **状态与损失细节优化**：在状态中显式拼接正运动学可得的 7 维 `ee_pose`（非特权信息，8 维 → 15 维），并将夹爪维度的 L1 损失权重提高至 `2.0~3.0`。
