# `train/rl/experiments/`

Local sandbox for trying multiple task/algorithm variants (e.g. PPO vs native RSL-RL SAC, MDP2 vs ManagerBasedRLEnv, reward ablations) without polluting `main`.

Everything inside this directory except this `README.md` is ignored by `.gitignore`.

## Promotion Workflow

1. Prototype variants under `train/rl/experiments/<task>_<variant>/` (or on a short-lived git branch `exp/<name>`).
2. Evaluate candidates with identical metrics and log results in `BENCHMARK.md`.
3. Promote **only the winning implementation** into `train/rl/x2studio_rl/tasks/` and export its curated bundle into `models/`.
