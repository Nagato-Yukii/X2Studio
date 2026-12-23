# X2Studio Agent Guidelines

Engineering rules for maintaining a clean, `mjlab`-style, agent-friendly RL workspace on **Isaac Lab `v3.1.0`** (`MDP2RLEnv` + `newton_mjwarp` + RSL-RL).

## Architecture & Single Source of Truth

- **Flat composition over inheritance**: Keep each task self-contained under `train/rl/x2studio_rl/tasks/<domain>/<task>/` with two core files (`env_cfg.py` and `agents/rsl_rl_ppo_cfg.py`). Prefer flat `mdp2.TaskCfg` composition over multi-layer config inheritance.
- **One canonical task per capability**: Never accumulate versioned or backup copies on `main` (no `*_v2`, `*_new`, `*_debug`, `*_bak`, or unused terms).
- **Hardware single source of truth**: All joint names, orderings, 0.9x limits, armatures, PD gains, action scales, default posture, and foot collision spheres live exclusively in `robot_specs/x2_ultra_spec.yaml`. Never hardcode hardware copies in task or algorithm code.
- **Pure, dual-backend MDP2 terms**: Keep custom terms self-contained with explicit `inputs` and `State` declarations, avoiding hidden global side effects. Maintain Warp/Torch parity and CUDA Graph capturability (`env.is_captured == True`).

## Experiment & Debugging Hygiene

- **Isolate exploration**: Run ablations, alternate algorithms (e.g. PPO vs SAC), or risky refactors on a short-lived branch (`exp/<name>`) or inside the gitignored `train/rl/experiments/` sandbox.
- **Override before copying**: Prefer CLI / Hydra overrides for hyperparameter sweeps instead of duplicating config files.
- **Promote only the winner**: Merge back to `main` only after verification, removing dead branches, fallback shims, and unused parameters.
- **No debug leftovers**: Never commit temporary eval scripts, rendered videos, scratch checkpoints, debug prints inside Warp kernels, or machine-local absolute paths (e.g. `/home/...`).

## Environment & Verification Gate

- Always activate the external Isaac Lab `v3.1.0` venv via `source ./env.sh`.
- Install/refresh editable package with:
  `uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl`
- **Never run bare `uv run`** inside the external Isaac Lab repo (it re-syncs against `uv.lock` and strips `x2studio_rl`).
- Never define Warp `@wp.func` / `@wp.kernel` inside `python -c`; always place them in a `.py` file.
- Before committing any `train/rl/` change, all checks below must pass:
  ```bash
  source ./env.sh
  isaaclab list_envs --keyword X2
  python train/rl/tests/test_walk.py
  git diff --check
  ```

## Model Promotion, Docs & Commits

- When promoting a new policy, update together:
  1. `models/<task>/policy.onnx` (standalone inline-weights ONNX) and `models/<task>/deploy_manifest.yaml` (updated SHA-256 and provenance).
  2. `BENCHMARK.md` with verified IsaacLab + MuJoCo Sim2Sim metrics.
  3. Both `README.md` (English) and `README_zh.md` (Chinese), sharing diagrams under `docs/`.
- Inspect `git status` and `git diff --cached` before committing; keep commits focused, atomic, and free of unrelated edits.
- When co-developing with Gemini or Codex, include the repository's standard `Co-authored-by` trailers:
  - `Co-authored-by: Gemini <200291788+gemini-code-assist@users.noreply.github.com>`
  - `Co-authored-by: Codex <267193182+codex@users.noreply.github.com>`
