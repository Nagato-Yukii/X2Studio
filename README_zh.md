# X2Studio

[English](README.md) | **简体中文**

面向 **智元 AgiBot X2 Ultra（31-DoF）** 的强化学习步态训练工作区，基于 **Isaac Lab `v3.1.0`**（`MDP2RLEnv` + `newton_mjwarp` + RSL-RL）。

## 已支持模型

| 模型 | 功能与范围 | 权重 |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | 平地全向行走、稳站与拉手跟走，真机可行 | [`models/walk/policy.onnx`](models/walk/policy.onnx) |

![X2-Walk-v0 网络架构](docs/walk_architecture.png)

## 目录结构

```text
X2Studio/
├── robot_specs/                 # 机器人规格唯一真源（x2_ultra_spec.yaml + USD）
├── train/
│   ├── rl/                      # 基于 Isaac Lab v3.1.0 的 x2studio_rl 训练包
│   │   ├── x2studio_rl/
│   │   │   ├── algo/            # MultiTaskAuxPPO、AuxVelActorModel、DualTaskCriticModel
│   │   │   ├── assets/          # X2 Ultra ArticulationCfg / ActuatorCfg
│   │   │   ├── mdp/             # 共享 MDP2 项、拉手柔顺牵引、矢状面对称增广
│   │   │   └── tasks/locomotion/walk/   # 统一 `X2-Walk-v0` 任务与 PPO 配置
│   │   ├── tests/               # 端到端物理、MDP2、PPO 与 ONNX 一致性测试
│   │   ├── experiments/         # 本地实验目录（除 README 外均 gitignore）
│   │   └── scripts/             # 已验证的训练与评估 CLI 命令
│   └── mani/                    # 预留：后续操作 / 全身 loco-mani 任务
├── deploy/                      # 预留：后续 Sim2Sim / Sim2Real 部署代码
├── docs/                        # 架构图与文档资源
├── models/walk/                 # 精选独立 ONNX 模型与 deploy_manifest.yaml
├── BENCHMARK.md                 # 已验证的 IsaacLab + MuJoCo Sim2Sim 评测指标
└── env.sh                       # 激活外部 Isaac Lab v3.1.0 虚拟环境
```

## 任务简介：`X2-Walk-v0`

单一 23-DoF 行走策略（**390 维 Actor 输入 -> 23 维关节位置目标**，其余 8 个手腕与头部被动关节采用纯阻尼 `Kp=0, Kd=1.5`），基于非对称多任务 PPO 训练：

- **全向速度跟踪与原地稳站**（`70%` 环境）：跟踪 `[vx, vy, wz]`，范围覆盖 `vx ∈ [-0.8, 1.0] m/s`、`vy ∈ [-0.5, 0.5] m/s`、`wz ∈ [-1.0, 1.0] rad/s`，配合双阈值迈步门控实现走停快速收敛且零原地踏步。
- **零指令拉手柔顺跟走**（`30%` 环境）：在 `velocity_commands = [0, 0, 0]` 下，对左右手腕施加持续外力，经矢状面对称的平面 + 偏心力矩导纳模型映射为等效速度。Actor 不接收任务 ID 或力传感器输入，通过本体感知历史与训练期 3D 等效速度辅助头（`aux_vel_head`，导出 ONNX 时移除）隐式推断拉动方向与力度。
- **分任务独立 Critic + 跨任务联合优势归一化**：`critic_cmd`（415 维）与 `critic_pull`（426 维，含特权手部外力特征）拥有完全独立的网络权重、归一化器与梯度裁剪，并在全部环境与双任务间统一归一化 GAE 优势。
- **全流程 CUDA Graph 捕获**：持续手部外力通过 Newton `permanent_wrench_composer` 配合预初始化实现（`env.is_captured == True`）。

## 环境配置

在外部安装 Isaac Lab **`v3.1.0`**（如 `../isaaclab3_1`），随后在其 `.venv` 中以 `--no-deps` 可编辑安装 `train/rl`：

```bash
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl
```

> **提示：** 激活虚拟环境后请直接运行 `isaaclab`（或 `uv run --no-sync isaaclab ...`）。在 Isaac Lab 仓库内直接运行裸 `uv run` 会按 `uv.lock` 重新同步环境，从而移除 `x2studio_rl` 的可编辑安装。

## 快速开始

```bash
source ./env.sh

# 检查任务注册
isaaclab list_envs --keyword X2

# 从零开始训练
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 4096 --max_iterations 6000 physics=newton_mjwarp

# 可选：从单 Critic 行走权重热启动
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 8194 --max_iterations 6000 \
    agent.algorithm.warm_start_checkpoint=/path/to/pretrained_model.pt \
    physics=newton_mjwarp

# 可视化评估权重
isaaclab play --rl_library rsl_rl --task X2-Walk-v0 --checkpoint latest --viz newton

# 运行回归测试套件
python train/rl/tests/test_walk.py
```

## 贡献者

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
