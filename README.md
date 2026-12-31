# X2Studio

**English** | [简体中文](README_zh.md)

Locomotion RL training workspace for **AgiBot X2 Ultra (31-DoF)** targeting **Isaac Lab `v3.1.0`** (`MDP2RLEnv` + `newton_mjwarp` + RSL-RL).

## Supported Models

| Model | Summary | Checkpoint |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | Flat-ground omni-walk, stand & hand-guide (**real-robot tested**) | [`models/walk/policy.onnx`](models/walk/policy.onnx) |
| `dreamwaq` (`X2-DreamWaQ-v0`) | Blind rough-terrain & stair locomotion (0–40 ms latency robust, **real-robot tested**) | [`models/dreamwaq/policy.onnx`](models/dreamwaq/policy.onnx) |
| `duet` (`X2-Duet-v0`) | Decoupled 13-DoF RL lower body + 17-DoF external upper body & height control (**real-robot tested**) | [`models/duet/policy.onnx`](models/duet/policy.onnx) |

## Task Overview

### (1) `walk` (`X2-Walk-v0`)

A single 23-DoF locomotion policy (**390-dim actor input -> 23-dim normalized actions** mapped via `default_pos + action_scale * action`, with 8 passive wrist/head joints in pure damping `Kp=0, Kd=1.5`) trained via Asymmetric Multi-Task PPO:

- **Omnidirectional velocity tracking + quiet standing** (`70%` of envs): tracks `[vx, vy, wz]` over `vx ∈ [-0.8, 1.0] m/s`, `vy ∈ [-0.35, 0.35] m/s`, `wz ∈ [-1.0, 1.0] rad/s` (including dedicated in-place yaw sampling), with natural double-support first-contact `feet_air_time`, soft-landing shaping, and dual-threshold stepping gates for quiet standing and smooth walk-to-stop.
- **Zero-command hand-guided compliance** (`30%` of envs): with `velocity_commands = [0, 0, 0]`, sustained wrist forces past a `14 N` deadband map through a sagittally symmetric heading-aligning + two-hand steering admittance model (straight pull walks straight, diagonal pull turns naturally toward the pull, two-hand differential steers in place). Without any task ID or force sensor, the actor infers human pull intent from proprioceptive history via an auxiliary 3D effective-velocity head (`aux_vel_head`, dropped at ONNX export).
- **Per-task independent critics + joint advantage normalization**: `critic_cmd` (415 dims) and `critic_pull` (426 dims, with privileged hand-force features) maintain fully isolated weights, normalizers, and gradient clipping while normalizing GAE advantages jointly across all environments and both tasks.
- **CUDA Graph-captured env stepping**: sustained wrist forces use Newton `permanent_wrench_composer` with pre-capture initialization (`env.is_captured == True`).

![X2-Walk-v0 Network Architecture](docs/walk_architecture.png)

### (2) `dreamwaq` (`X2-DreamWaQ-v0`)

A blind rough-terrain & stair locomotion policy (**410-dim actor input = 82×5 step-major history -> 23-dim unclipped actions**, with 8 passive wrist/head joints in pure damping `Kp=0, Kd=1.5`) trained across nine procedural rough terrains (ascending/descending stairs up to 23 cm, random boxes, random rough, waves, slopes, and double pits):

- **Decoupled Context-Aided Estimator (`DreamWaQPPO`)**: Encodes 5-step proprioceptive history (including 0.8 s gait phase clock) into an explicit 3D base velocity estimate (gradient-decoupled from VAE reconstruction) and a 16D terrain latent `z`. Training-only critic, decoder, and variance heads are dropped at ONNX export.
- **Latency & Standing Robustness**: Trained with discrete `0 / 20 / 40 ms` action delay randomization, dual-threshold quiet-standing gait gating, 12-sphere terrain-relative foot swing clearance, and 10-substep uncapped contact force regularization.

![X2-DreamWaQ-v0 Network Architecture](docs/dreamwaq_architecture.png)

### (3) `duet` (`X2-Duet-v0`)

A manipulation-agnostic decoupled loco-manipulation policy (**425-dim actor input = 85×5 term-major history -> 13-DoF RL actions** for 12 legs + `waist_roll`, while 17 upper-body joints — `waist_yaw/pitch`, 14 arm joints including wrists, and `head_yaw` — are driven externally with `UpperBodyCompensator` and dummy `head_pitch` is held at 0):

- **Height & Upper-Body Decoupling**: Tracks omnidirectional velocity (`vx ∈ [-0.8, 1.0] m/s`, `vy ∈ [-0.35, 0.35] m/s`, `wz ∈ [-1.0, 1.0] rad/s`), standing pelvis height `0.40–0.65 m`, and walking height `0.50–0.60 m` (`0.80 s` gait clock; RL stabilizes `waist_roll` while external controller drives `waist_yaw/pitch` + 14 arms with gravity/payload compensation and optional IMU world-level torso stabilization).
- **Light Footsteps & Payload Robustness**: Trained with X2 safe upper-body workspace limits, `0.0–1.0 kg` per-hand payload + upper-body PD gain randomization (`0.7–1.3×`), pelvis-anchored posture rewards, `soft_landing` + `feet_force` light-footstep shaping, sagittal mirror loss, and two-stage entropy decay (`0.01 -> 0.004`).

![X2-Duet-v0 Network Architecture](docs/duet_architecture.png)

![UpperBodyCompensator Control Architecture](docs/upper_body_compensator.png)

## Quickstart

```bash
export ISAACLAB_ROOT=/path/to/isaaclab3_1   # optional if placed at ../isaaclab3_1
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl  # first time only

# Verify task registration
isaaclab list_envs --keyword X2

# Single-stage training from scratch (use --num_envs 512 on 8 GB GPUs)
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 8194 --max_iterations 8000 physics=newton_mjwarp

# Blind rough-terrain DreamWaQ training
isaaclab train --rl_library rsl_rl --task X2-DreamWaQ-v0 \
    --num_envs 4096 --max_iterations 20000 physics=newton_mjwarp

# Decoupled upper/lower-body DUET training
isaaclab train --rl_library rsl_rl --task X2-Duet-v0 \
    --num_envs 4096 --max_iterations 20000 physics=newton_mjwarp

# Visualize a checkpoint
isaaclab play --rl_library rsl_rl --task X2-Walk-v0 --checkpoint latest --viz newton
```

For ROS 2 Sim2Sim / real-robot test deployment (run in a **separate shell** without the RL Python 3.12 venv), see [`deploy/README.md`](deploy/README.md).

![X2Studio Deployment Architecture](docs/deploy_architecture.png)

### Onboard Untethered Deployment (`deploy/onboard/`)

Run X2Studio directly on the robot's onboard **Jetson Orin NX (PC2, `10.0.1.41`, `aarch64`)** and control all three policies (`Walk` / `DreamWaQ` / `DUET`) untethered with the robot's stock **PS5 DualSense** Bluetooth controller — no external laptop required:

- **Zero-dependency PC1 bridge**: `deploy/onboard/pc1_js_forwarder.py` reads the stock paired DualSense (`/dev/input/js0` on PC1 `10.0.1.40`) and streams UDP `:19855` to PC2 without altering factory Bluetooth pairing.
- **Single-node PS5 teleop + full safety parity**: `deploy/onboard/ps5_teleop.py` handles UDP reception, `/joy` publication, `1.0 → 0.0` mode pulses, `L1` Deadman (with mandatory release-to-rearm), `0.5 s` watchdog, and `Create` / `L1+R1+Create` E-STOP, alongside C++ `60°` tilt protection.
- **Pre-launch safety gate & 500 Hz RT control**: `deploy/onboard/start_onboard.sh` verifies `/aima/hal/joint/leg/command` has zero active publishers (preventing conflicts with stock `mc`), stops unused PC2 perception apps (`slam`, `perception`, `pnc`, `hal_camera`), filters FastDDS RTPS log spam, disables 500 Hz debug telemetry, and launches `ros2_control_node` under `SCHED_FIFO chrt -f 50` (verified **500.3 Hz, max dt 2.08 ms** onboard).

See [deploy/onboard/README.md](deploy/onboard/README.md) for the one-time PC2 build (including Fast CDR v2 overlay), launch commands, and PS5 button map.

![X2Studio Onboard Deployment Architecture](docs/onboard_deploy_architecture.png)

## References

### Repositories

- [Isaac Lab (`v3.1.0`)](https://github.com/isaac-sim/IsaacLab) — `MDP2RLEnv`, Newton MJWarp physics backend, and CUDA Graph execution.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — On-policy PPO runner, empirical observation normalization, and mirror-loss symmetry.
- [mjlab](https://github.com/mujocolab/mjlab) — Flat, compositional, agent-friendly RL workspace philosophy.
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) — Humanoid locomotion reward shaping, lateral stability regularization, and push randomization.
- [whole_body_tracking (BeyondMimic)](https://github.com/HybridRobotics/whole_body_tracking) — Armature-based 2nd-order PD / action-scale parameterization and joint velocity limit handling.
- [Link-U-OS/rl_deploy](https://github.com/Link-U-OS/rl_deploy) — ROS 2 `ros2_control` hardware abstraction (`legged_system`) and safety FSM (`rl_controllers`) adapted in `deploy/`.
- [G1Studio](https://github.com/Nagato-Yukii/G1Studio) & [DUET (Kapalik Khanal)](https://github.com/kapalikkhanal) ([Project Page](https://kapalik.com/)) — Decoupled upper/lower-body DUET loco-manipulation design and Unitree G1 reference workflow.
- [AimRT](https://github.com/AimRT/AimRT) & [AgibotTech](https://github.com/AgibotTech) ([AimDK X2 Docs](https://x2-aimdk.agibot.com/)) — ROS 2 transport middleware, `aimdk_msgs` protocol, and AgiBot X2 Ultra platform resources.

### Papers

- **DUET** — *DUET: Decoupled Upper- and Lower-Body Execution for Task-Agnostic Humanoid Loco-Manipulation* ([arXiv:2610.23872](https://arxiv.org/abs/2610.23872)). Inspired the manipulation-agnostic decoupled lower-body RL + external upper-body control architecture in `X2-Duet-v0`.

- **SuperSONIC** — *SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation*, NVIDIA GEAR Lab ([Project Page](https://nvlabs.github.io/SuperSONIC/)). Inspired the Per-Task Critics multi-task architecture, auxiliary reconstruction module, and diagram style.
- **BeyondMimic** — *BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion* ([arXiv:2508.08241](https://arxiv.org/abs/2508.08241)). Informed the actuator PD / action-scale formulation and soft/hard joint velocity limits.
- **DreamWaQ** — *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning* ([arXiv:2301.10602](https://arxiv.org/abs/2301.10602)). Inspired the auxiliary velocity estimation from proprioceptive history.

## Contributors

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
