# X2Studio

**English** | [简体中文](README_zh.md)

Locomotion RL training workspace for **AgiBot X2 Ultra (31-DoF)** targeting **Isaac Lab `v3.1.0`** (`MDP2RLEnv` + `newton_mjwarp` + RSL-RL).

## Supported Models

| Model | Summary | Checkpoint |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | Flat-ground omni-walk, stand & hand-guide (Sim2Real ready) | [`models/walk/policy.onnx`](models/walk/policy.onnx) |

## Task Overview

### (1) `walk` (`X2-Walk-v0`)

A single 23-DoF locomotion policy (**390-dim actor input -> 23-dim joint position target**, 8 passive wrist/head joints in pure damping `Kp=0, Kd=1.5`) trained via Asymmetric Multi-Task PPO:

- **Omnidirectional velocity tracking + quiet standing** (`70%` of envs): tracks `[vx, vy, wz]` over `vx ∈ [-0.8, 1.0] m/s`, `vy ∈ [-0.5, 0.5] m/s`, `wz ∈ [-1.0, 1.0] rad/s`, with dual-threshold stepping gates so walk-to-stop settles quickly with zero in-place marching.
- **Zero-command hand-guided compliance** (`30%` of envs): with `velocity_commands = [0, 0, 0]`, sustained forces on the wrists are mapped through a sagittally symmetric planar + eccentric-torque admittance model. Without any task ID or force sensor, the actor infers human pull direction/magnitude from proprioceptive history via an auxiliary 3D effective-velocity head (`aux_vel_head`, dropped at ONNX export).
- **Per-task independent critics + joint advantage normalization**: `critic_cmd` (415 dims) and `critic_pull` (426 dims, with privileged hand-force features) maintain fully isolated weights, normalizers, and gradient clipping while normalizing GAE advantages jointly across all environments and both tasks.
- **Full CUDA Graph capture**: sustained wrist forces use Newton `permanent_wrench_composer` with pre-capture initialization (`env.is_captured == True`).

![X2-Walk-v0 Network Architecture](docs/walk_architecture.png)

## Quickstart

```bash
export ISAACLAB_ROOT=/path/to/isaaclab3_1   # optional if placed at ../isaaclab3_1
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl  # first time only

# Verify task registration
isaaclab list_envs --keyword X2

# Train from scratch (use --num_envs 512 on 8 GB GPUs)
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 4096 --max_iterations 6000 physics=newton_mjwarp

# Optional warm-start from a pretrained single-critic walk checkpoint
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 8194 --max_iterations 6000 \
    agent.algorithm.warm_start_checkpoint=/path/to/pretrained_model.pt \
    physics=newton_mjwarp

# Visualize a checkpoint
isaaclab play --rl_library rsl_rl --task X2-Walk-v0 --checkpoint latest --viz newton

# Run verification test suite
python train/rl/tests/test_walk.py
```

For ROS 2 Sim2Sim / real-robot test deployment (run in a **separate shell** without the RL Python 3.12 venv), see [`deploy/README.md`](deploy/README.md).

## References

### Repositories

- [Isaac Lab (`v3.1.0`)](https://github.com/isaac-sim/IsaacLab) — `MDP2RLEnv`, Newton MJWarp physics backend, and CUDA Graph execution.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — On-policy PPO runner, empirical observation normalization, and mirror-loss symmetry.
- [mjlab](https://github.com/mujocolab/mjlab) — Flat, compositional, agent-friendly RL workspace philosophy.
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) — Humanoid locomotion reward shaping, lateral stability regularization, and push randomization.
- [whole_body_tracking (BeyondMimic)](https://github.com/HybridRobotics/whole_body_tracking) — Armature-based 2nd-order PD / action-scale parameterization and joint velocity limit handling.
- [Link-U-OS/rl_deploy](https://github.com/Link-U-OS/rl_deploy) — ROS 2 `ros2_control` hardware abstraction (`legged_system`) and safety FSM (`rl_controllers`) adapted in `deploy/`.
- [AimRT](https://github.com/AimRT/AimRT) & [AgibotTech](https://github.com/AgibotTech) ([AimDK X2 Docs](https://x2-aimdk.agibot.com/)) — ROS 2 transport middleware, `aimdk_msgs` protocol, and AgiBot X2 Ultra platform resources.

### Papers

- **SuperSONIC** — *SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation*, NVIDIA GEAR Lab ([Project Page](https://nvlabs.github.io/SuperSONIC/)). Inspired the Per-Task Critics multi-task architecture, auxiliary reconstruction module, and diagram style.
- **BeyondMimic** — *BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion* ([arXiv:2508.08241](https://arxiv.org/abs/2508.08241)). Informed the actuator PD / action-scale formulation and soft/hard joint velocity limits.
- **DreamWaQ** — *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning* ([arXiv:2301.10602](https://arxiv.org/abs/2301.10602)). Inspired the auxiliary velocity estimation from proprioceptive history.

## Contributors

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
