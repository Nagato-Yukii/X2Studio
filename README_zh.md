# X2Studio

[English](README.md) | **简体中文**

面向 **智元 AgiBot X2 Ultra（31-DoF）** 的强化学习步态训练工作区，基于 **Isaac Lab `v3.1.0`**（`MDP2RLEnv` + `newton_mjwarp` + RSL-RL）。

## 已支持模型

| 模型 | 功能与范围 | 权重 |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | 平地全向行走、稳站与拉手跟走（**真机已测试**） | [`models/walk/policy.onnx`](models/walk/policy.onnx) |
| `dreamwaq` (`X2-DreamWaQ-v0`) | 盲走复杂地形与上下楼梯（抗 0–40 ms 控制延迟，**真机已测试**） | [`models/dreamwaq/policy.onnx`](models/dreamwaq/policy.onnx) |
| `duet` (`X2-Duet-v0`) | 上下半身解耦控制（13-DoF 下肢 RL + 17-DoF 外部上肢轨迹 + 站/走高度控制，**真机已测试**） | [`models/duet/policy.onnx`](models/duet/policy.onnx) |

## 任务简介

### (1) `walk`（`X2-Walk-v0`）

单一 23-DoF 行走策略（**390 维 Actor 输入 -> 23 维归一化动作**，经 `default_pos + action_scale * action` 映射为关节位置目标；其余 8 个手腕与头部被动关节采用纯阻尼 `Kp=0, Kd=1.5`），基于非对称多任务 PPO 训练：

- **全向速度跟踪与原地稳站**（`70%` 环境）：跟踪 `[vx, vy, wz]`，范围覆盖 `vx ∈ [-0.8, 1.0] m/s`、`vy ∈ [-0.35, 0.35] m/s`、`wz ∈ [-1.0, 1.0] rad/s`（含独立原地转圈采样），配合允许自然双支撑重合的首触 `feet_air_time`、轻落脚奖励与双阈值迈步门控，实现低晃动自然步态与零原地踏步。
- **零指令拉手柔顺跟走**（`30%` 环境）：在 `velocity_commands = [0, 0, 0]` 下，超过 `14 N` 死区的持续手腕外力经矢状面对称的朝向对齐 + 双手差动转向导纳模型映射为等效速度（直拉直走、斜前拉自然边走边转向、双手一推一拉原地转向）。Actor 不接收任务 ID 或力传感器输入，通过本体感知历史与训练期 3D 等效速度辅助头（`aux_vel_head`，导出 ONNX 时移除）隐式推断拉动意图。
- **分任务独立 Critic + 跨任务联合优势归一化**：`critic_cmd`（415 维）与 `critic_pull`（426 维，含特权手部外力特征）拥有完全独立的网络权重、归一化器与梯度裁剪，并在全部环境与双任务间统一归一化 GAE 优势。
- **环境步进 CUDA Graph 捕获**：持续手部外力通过 Newton `permanent_wrench_composer` 配合预初始化实现（`env.is_captured == True`）。

![X2-Walk-v0 网络架构](docs/walk_architecture.png)

### (2) `dreamwaq`（`X2-DreamWaQ-v0`）

盲走复杂地形与上下楼梯策略（**410 维 Actor 输入 = 82×5 step-major 历史帧 -> 23 维无裁剪动作**，其余 8 个手腕与头部被动关节采用纯阻尼 `Kp=0, Kd=1.5`），在 9 类程序化复杂地形（最高 23 cm 上下楼梯、随机台阶盒、粗糙地面、波浪、斜坡、双深坑高台）上训练：

- **梯度解耦上下文估计器（`DreamWaQPPO`）**：从 5 步本体感知历史（含 0.8 s 步态相位时钟）编码显式 3D 基座速度估计（与 VAE 重建梯度解耦）与 16 维地形隐变量 `z`；导出 ONNX 时移除训练期 Critic、Decoder 与方差头。
- **延迟与静立鲁棒性**：结合 `0 / 20 / 40 ms` 离散动作延迟随机化、双阈值零速静立门控、12 球面局部地形相对抬脚净空奖励及 10 子步无上限落脚冲击力惩罚。

![X2-DreamWaQ-v0 网络架构](docs/dreamwaq_architecture.png)

### (3) `duet`（`X2-Duet-v0`）

面向操作无关的上下半身解耦运控策略（**425 维 Actor 输入 = 85×5 term-major 历史帧 -> 13 维下肢 RL 动作**，控制 12 腿 + `waist_roll`；`waist_yaw/pitch` + 14 全臂（含 6 腕）+ `head_yaw` 共 17-DoF 由外部上肢补偿控制器 `UpperBodyCompensator` 驱动，虚假自由度 `head_pitch` 锁零）：

- **高度与上肢解耦控制**：支持全向速度跟踪（`vx ∈ [-0.8, 1.0] m/s`、`vy ∈ [-0.35, 0.35] m/s`、`wz ∈ [-1.0, 1.0] rad/s`）、站立骨盆高度 `0.40–0.65 m`、行走高度 `0.50–0.60 m`（`0.80 s` 步态周期）；RL 稳定 `waist_roll`，上肢补偿器支持未知末端静负载抗扰及可选 IMU 世界系躯干竖直自稳。
- **轻脚步与外载鲁棒性**：采用 X2 安全上肢工作空间、单手 `0.0–1.0 kg` 负载与上肢 `0.7–1.3×` PD 随机化（兼容部署侧重力补偿与可变 PD）、骨盆锚定姿态奖励、`soft_landing` + `feet_force` 轻脚步整形、矢状面镜像损失与两阶段熵衰减（`0.01 → 0.004`）。

![X2-Duet-v0 网络架构](docs/duet_architecture.png)

![UpperBodyCompensator 上肢补偿控制器架构](docs/upper_body_compensator.png)

## 快速开始

```bash
export ISAACLAB_ROOT=/path/to/isaaclab3_1   # 若位于 ../isaaclab3_1 可省略
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl  # 首次运行需执行

# 检查任务注册
isaaclab list_envs --keyword X2

# 单阶段从零训练（8 GB 显存建议改用 --num_envs 512）
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 8194 --max_iterations 8000 physics=newton_mjwarp

# 复杂地形盲走 DreamWaQ 训练
isaaclab train --rl_library rsl_rl --task X2-DreamWaQ-v0 \
    --num_envs 4096 --max_iterations 20000 physics=newton_mjwarp

# 上下半身解耦 DUET 训练
isaaclab train --rl_library rsl_rl --task X2-Duet-v0 \
    --num_envs 4096 --max_iterations 20000 physics=newton_mjwarp

# 可视化评估权重
isaaclab play --rl_library rsl_rl --task X2-Walk-v0 --checkpoint latest --viz newton
```

ROS 2 仿真（Sim2Sim）与真机测试部署请见 [`deploy/README.md`](deploy/README.md)（请在**独立终端**中运行，避免与训练侧 Python 3.12 虚拟环境混用）。

![X2Studio 部署架构](docs/deploy_architecture.png)

### 机载脱机部署（`deploy/onboard/`）

支持将 X2Studio 控制器直接部署在机器人机载 **Jetson Orin NX（PC2，`10.0.1.41`，`aarch64`）** 上，拔掉网线即可用机器人原配 **PS5 DualSense** 蓝牙手柄热切换控制全部三套策略（`Walk` / `DreamWaQ` / `DUET`）：

- **PC1 零依赖转发**：`deploy/onboard/pc1_js_forwarder.py` 直接读取原厂已配对的 PC1（`10.0.1.40`）`/dev/input/js0` 并通过机内 UDP `:19855` 转发至 PC2，不改动原厂蓝牙配对。
- **单节点 PS5 遥操作与完整安全防护**：`deploy/onboard/ps5_teleop.py` 集成 UDP 接收、`/joy` 发布、`1.0 → 0.0` 模式脉冲解锁、`L1` Deadman（启动/超时/急停后强制松手重武装）、`0.5 s` 看门狗与 `Create` / `L1+R1+Create` 紧急阻尼，与 C++ 侧 `60°` 倾角阻尼保护完全一致。
- **启动前安全门禁与 500 Hz 实时控制**：`deploy/onboard/start_onboard.sh` 自动检查 `/aima/hal/joint/leg/command` 发布者为 0（防止原厂 `mc` 未停或复活抢控制权）、关闭 PC2 上无用的感知进程（`slam`/`perception`/`pnc`/`hal_camera`）、过滤 FastDDS 刷屏日志、关闭 500 Hz 调试遥测，并以 `SCHED_FIFO chrt -f 50` 启动 `ros2_control_node`（机载实测 **500.3 Hz，max dt 2.08 ms**）。

详细 PC2 首次编译步骤（含 Fast CDR v2 消息覆盖层）、一键启动与 PS5 按键表见 [deploy/onboard/README.md](deploy/onboard/README.md)。

![X2Studio 机载部署架构](docs/onboard_deploy_architecture.png)

## 参考

### 开源仓库

- [Isaac Lab (`v3.1.0`)](https://github.com/isaac-sim/IsaacLab) — 提供 `MDP2RLEnv`、Newton MJWarp 物理后端与 CUDA Graph 捕获框架。
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — 提供 On-policy PPO 训练器、经验观测归一化与矢状面镜像对称损失扩展。
- [mjlab](https://github.com/mujocolab/mjlab) — 启发了扁平化、组合式、对 Agent 友好的 RL 工程组织风格。
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) — 参考了人形机器人全向步态奖励整形、横向稳定正则与外推随机化设计。
- [whole_body_tracking (BeyondMimic)](https://github.com/HybridRobotics/whole_body_tracking) — 参考了基于转子惯量的二阶 PD / `action_scale` 参数化与关节速度软硬限位处理。
- [Link-U-OS/rl_deploy](https://github.com/Link-U-OS/rl_deploy) — `deploy/` 中的 ROS 2 `ros2_control` 硬件抽象层（`legged_system`）与安全状态机框架（`rl_controllers`）基于其精简适配。
- [G1Studio](https://github.com/Nagato-Yukii/G1Studio) 与 [DUET (Kapalik Khanal)](https://github.com/kapalikkhanal)（[项目主页](https://kapalik.com/)）— 参考了上下半身解耦 DUET 运控架构与 Unitree G1 工程化实践。
- [AimRT](https://github.com/AimRT/AimRT) 与 [AgibotTech](https://github.com/AgibotTech)（[AimDK X2 文档](https://x2-aimdk.agibot.com/)）— 提供 ROS 2 通信中间件、`aimdk_msgs` 协议与智元 X2 Ultra 平台资源。

### 参考论文

- **DUET** — *DUET: Decoupled Upper- and Lower-Body Execution for Task-Agnostic Humanoid Loco-Manipulation*（[arXiv:2610.23872](https://arxiv.org/abs/2610.23872)）：启发了 `X2-Duet-v0` 的操作无关上下半身解耦下肢 RL + 外部上肢控制架构。

- **SuperSONIC** — *SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation*, NVIDIA GEAR Lab（[项目主页](https://nvlabs.github.io/SuperSONIC/)）：启发了分任务独立 Critic（Per-Task Critics）多任务架构、训练期辅助重建模块（reconstructed module）与架构图风格。
- **BeyondMimic** — *BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion*（[arXiv:2508.08241](https://arxiv.org/abs/2508.08241)）：参考了执行器 PD / 动作缩放公式与关节速度护栏设计。
- **DreamWaQ** — *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning*（[arXiv:2301.10602](https://arxiv.org/abs/2301.10602)）：启发了基于本体感知历史的辅助速度估计思路。

## 贡献者

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
