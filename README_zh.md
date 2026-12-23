# X2Studio

[English](README.md) | **简体中文**

面向 **智元 AgiBot X2 Ultra（31-DoF）** 的强化学习步态训练工作区，基于 **Isaac Lab `v3.1.0`**（`MDP2RLEnv` + `newton_mjwarp` + RSL-RL）。

## 已支持模型

| 模型 | 功能与范围 | 权重 |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | 平地全向行走、稳站与拉手跟走，真机可行 | [`models/walk/policy.onnx`](models/walk/policy.onnx) |

## 任务简介

### (1) `walk`（`X2-Walk-v0`）

单一 23-DoF 行走策略（**390 维 Actor 输入 -> 23 维关节位置目标**，其余 8 个手腕与头部被动关节采用纯阻尼 `Kp=0, Kd=1.5`），基于非对称多任务 PPO 训练：

- **全向速度跟踪与原地稳站**（`70%` 环境）：跟踪 `[vx, vy, wz]`，范围覆盖 `vx ∈ [-0.8, 1.0] m/s`、`vy ∈ [-0.5, 0.5] m/s`、`wz ∈ [-1.0, 1.0] rad/s`，配合双阈值迈步门控实现走停快速收敛且零原地踏步。
- **零指令拉手柔顺跟走**（`30%` 环境）：在 `velocity_commands = [0, 0, 0]` 下，对左右手腕施加持续外力，经矢状面对称的平面 + 偏心力矩导纳模型映射为等效速度。Actor 不接收任务 ID 或力传感器输入，通过本体感知历史与训练期 3D 等效速度辅助头（`aux_vel_head`，导出 ONNX 时移除）隐式推断拉动方向与力度。
- **分任务独立 Critic + 跨任务联合优势归一化**：`critic_cmd`（415 维）与 `critic_pull`（426 维，含特权手部外力特征）拥有完全独立的网络权重、归一化器与梯度裁剪，并在全部环境与双任务间统一归一化 GAE 优势。
- **全流程 CUDA Graph 捕获**：持续手部外力通过 Newton `permanent_wrench_composer` 配合预初始化实现（`env.is_captured == True`）。

![X2-Walk-v0 网络架构](docs/walk_architecture.png)

## 快速开始

```bash
export ISAACLAB_ROOT=/path/to/isaaclab3_1   # 若位于 ../isaaclab3_1 可省略
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl  # 首次运行需执行

# 检查任务注册
isaaclab list_envs --keyword X2

# 从零开始训练（8 GB 显存建议改用 --num_envs 512）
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

ROS 2 仿真（Sim2Sim）与真机测试部署请见 [`deploy/README.md`](deploy/README.md)（请在**独立终端**中运行，避免与训练侧 Python 3.12 虚拟环境混用）。

## 贡献者

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
