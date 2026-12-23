# `train/rl/scripts/`

Verified Isaac Lab `v3.1.0` CLI commands for `X2-Walk-v0` (`MDP2RLEnv` + `newton_mjwarp` + `MultiTaskAuxPPO` + sagittal mirror loss).

Activate the shared virtualenv first (do **not** run bare `uv run`, which would re-sync and strip the editable `x2studio_rl` install):

```bash
export ISAACLAB_ROOT=/path/to/isaaclab3_1   # optional if placed at ../isaaclab3_1
source ./env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e ./train/rl  # first time only

# List registered X2 tasks
isaaclab list_envs --keyword X2

# Train from scratch
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 4096 --max_iterations 6000 physics=newton_mjwarp

# Train with warm-start from a pretrained single-critic walk checkpoint
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --num_envs 8194 --max_iterations 6000 \
    agent.algorithm.warm_start_checkpoint=/path/to/pretrained_model.pt \
    physics=newton_mjwarp

# Resume an existing X2-Walk-v0 run (automatically skips warm-start)
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --checkpoint latest physics=newton_mjwarp

# Or resume from an explicit checkpoint path
isaaclab train --rl_library rsl_rl --task X2-Walk-v0 \
    --checkpoint logs/rsl_rl/x2_walk_ppo/<run_dir>/model_5999.pt physics=newton_mjwarp

# Play / visualize a checkpoint
isaaclab play --rl_library rsl_rl --task X2-Walk-v0 --checkpoint latest --viz newton

# Run local verification tests
python train/rl/tests/test_walk.py
```

On an 8 GB VRAM GPU (e.g. RTX 4060 Laptop), start with `--num_envs 256`–`512`; on a 16 GB GPU (e.g. RTX 5070 Ti), `--num_envs 8194` uses ~8.2 GB VRAM at ~96k steps/s.
