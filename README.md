# X2Studio

Workspace for **AgiBot X2 Ultra (31-DoF)** locomotion RL training (and future manipulation & deployment).

## Directory Layout

```text
X2Studio/
├── robot_specs/          # Single source of truth (x2_ultra_spec.yaml)
├── train/
│   ├── rl/               # x2studio_rl package targeting Isaac Lab v3.1.0
│   │   ├── x2studio_rl/
│   │   │   ├── assets/   # X2 Ultra ArticulationCfg / ActuatorCfg
│   │   │   ├── mdp/      # Shared MDP / MDP2 terms
│   │   │   ├── agents/   # RSL-RL PPO & native SAC config templates
│   │   │   └── tasks/locomotion/{flat_omni,stairs,decoupled_wbc}/
│   │   ├── experiments/  # Local multi-variant sandbox (gitignored except README)
│   │   └── scripts/      # Training & evaluation usage docs/scripts
│   └── mani/             # Empty placeholder for future manipulation / VLA
├── deploy/               # Empty placeholder (future Sim2Sim / Sim2Real reusing x2ultraDeploy)
├── models/               # Curated ONNX + deploy_cfg.yaml bundles
├── BENCHMARK.md          # Experiment comparison & promotion table
└── env.sh                # Activates external Isaac Lab v3.1.0 venv
```

## Isaac Lab v3.1.0 Environment (External Shared Venv)

Isaac Lab **`v3.1.0`** (`ea68a5be`) is installed externally at `/home/suzumiyaharuhi/Desktop/isaaclab3_1` using a `uv`-managed `.venv` (reusing cached Python 3.12 and PyTorch/CUDA wheels via hardlinks).

`train/rl` is editable-installed into that `.venv` with `--no-deps`, so Isaac Lab's locked dependencies remain untouched.

```bash
source /home/suzumiyaharuhi/Desktop/X2Studio/env.sh
python -c "import isaaclab, x2studio_rl; spec = x2studio_rl.load_robot_spec(); print(spec['robot_name'], len(spec['joints']['names']))"
```

> **Important:** Invoke `isaaclab` directly from the activated venv (or `uv run --no-sync isaaclab ...`). Running bare `uv run` inside `/home/suzumiyaharuhi/Desktop/isaaclab3_1` will re-sync against `uv.lock` and remove the editable `x2studio_rl` install.

## Key Isaac Lab v3.1.0 Capabilities

- **MDP2 (compiled MDP):** `isaaclab_experimental.mdp2` + `isaaclab_experimental.envs:MDP2RLEnv`
- **Native RSL-RL SAC:** `rsl-rl-lib-extras==6.0.0.2`, `isaaclab_rl.rsl_rl.sac_cfg:RslRlSacRunnerCfg` (`rsl_rl_sac_cfg_entry_point`)
- **Default physics backend:** `newton_mjwarp` (Newton `1.9.0` + Warp `1.20.1`)

## Quickstart: `X2-Flat-Omni-v0` (MDP2 + PPO / FlashSAC)

```bash
source /home/suzumiyaharuhi/Desktop/X2Studio/env.sh

# Sanity check registration
isaaclab list_envs --keyword X2

# PPO
isaaclab train --rl_library rsl_rl --task X2-Flat-Omni-v0 \
    --num_envs 512 --max_iterations 3000 physics=newton_mjwarp

# Native RSL-RL FlashSAC
isaaclab train --rl_library rsl_rl --agent rsl_rl_sac_cfg_entry_point \
    --task X2-Flat-Omni-v0 --num_envs 512 --max_iterations 6600 physics=newton_mjwarp
```

## Workflow: Experiment -> Benchmark -> Promote

1. Run ablations (PPO vs SAC, MDP2 vs Manager, reward tuning) under `train/rl/experiments/` or on `exp/*` branches.
2. Record metrics and Sim2Sim outcomes in `BENCHMARK.md`.
3. Promote only the winning task code to `train/rl/x2studio_rl/tasks/` and its curated bundle to `models/` on `main`.
