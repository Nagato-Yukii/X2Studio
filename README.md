# X2Studio

**English** | [简体中文](README_zh.md)

Locomotion RL training workspace for **AgiBot X2 Ultra (31-DoF)** targeting **Isaac Lab `v3.1.0`** (`MDP2RLEnv` + `newton_mjwarp` + RSL-RL).

## Supported Models

| Model | Summary | Checkpoint |
| --- | --- | --- |
| `walk` (`X2-Walk-v0`) | Flat-ground omni-walk, stand & hand-guide (Sim2Real ready) | [`models/walk/policy.onnx`](models/walk/policy.onnx) |

![X2-Walk-v0 Network Architecture](docs/walk_architecture.png)

## Directory Layout

```text
X2Studio/
├── robot_specs/                 # Single source of truth (x2_ultra_spec.yaml + USD)
├── train/
│   ├── rl/                      # x2studio_rl package targeting Isaac Lab v3.1.0
│   │   ├── x2studio_rl/
│   │   │   ├── algo/            # MultiTaskAuxPPO, AuxVelActorModel, DualTaskCriticModel
│   │   │   ├── assets/          # X2 Ultra ArticulationCfg / ActuatorCfg
│   │   │   ├── mdp/             # Shared MDP2 terms, hand-guided compliance, sagittal symmetry
│   │   │   └── tasks/locomotion/walk/   # Unified `X2-Walk-v0` task & PPO runner config
│   │   ├── tests/               # End-to-end physics, MDP2, PPO, and ONNX parity tests
│   │   ├── experiments/         # Local scratch sandbox (gitignored except README)
│   │   └── scripts/             # Verified CLI training & evaluation commands
│   └── mani/                    # Placeholder for future manipulation / loco-mani
├── deploy/                      # Placeholder for future Sim2Sim / Sim2Real deployment
├── docs/                        # Architecture diagrams and documentation assets
├── models/walk/                 # Curated standalone ONNX + deploy_manifest.yaml bundle
├── BENCHMARK.md                 # Verified IsaacLab + MuJoCo Sim2Sim metrics
└── env.sh                       # Activates external Isaac Lab v3.1.0 venv
```

## Task Overview: `X2-Walk-v0`

A single 23-DoF locomotion policy (**390-dim actor input -> 23-dim joint position target**, 8 passive wrist/head joints in pure damping `Kp=0, Kd=1.5`) trained via Asymmetric Multi-Task PPO:

- **Omnidirectional velocity tracking + quiet standing** (`70%` of envs): tracks `[vx, vy, wz]` over `vx ∈ [-0.8, 1.0] m/s`, `vy ∈ [-0.5, 0.5] m/s`, `wz ∈ [-1.0, 1.0] rad/s`, with dual-threshold stepping gates so walk-to-stop settles quickly with zero in-place marching.
- **Zero-command hand-guided compliance** (`30%` of envs): with `velocity_commands = [0, 0, 0]`, sustained forces on the wrists are mapped through a sagittally symmetric planar + eccentric-torque admittance model. Without any task ID or force sensor, the actor infers human pull direction/magnitude from proprioceptive history via an auxiliary 3D effective-velocity head (`aux_vel_head`, dropped at ONNX export).
- **Per-task independent critics + joint advantage normalization**: `critic_cmd` (415 dims) and `critic_pull` (426 dims, with privileged hand-force features) maintain fully isolated weights, normalizers, and gradient clipping while normalizing GAE advantages jointly across all environments and both tasks.
- **Full CUDA Graph capture**: sustained wrist forces use Newton `permanent_wrench_composer` with pre-capture initialization (`env.is_captured == True`).

## Environment Setup

Install Isaac Lab **`v3.1.0`** externally (e.g. `../isaaclab3_1`), then editable-install `train/rl` into its `.venv` with `--no-deps`:

```bash
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl
```

> **Note:** Invoke `isaaclab` directly from the activated venv (or `uv run --no-sync isaaclab ...`). Running bare `uv run` inside the Isaac Lab repo will re-sync against `uv.lock` and strip the editable `x2studio_rl` install.

## Quickstart

```bash
source ./env.sh

# Verify task registration
isaaclab list_envs --keyword X2

# Train from scratch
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

## Contributors

- **Nagato-Yukii**
- **Gemini** (Google DeepMind)
- **GPT** (OpenAI)
