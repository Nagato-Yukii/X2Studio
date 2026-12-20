# `train/rl/scripts/`

Verified Isaac Lab `v3.1.0` CLI commands for `X2-Flat-Omni-v0` (`MDP2RLEnv` + `newton_mjwarp` + sagittal symmetry).

Activate the shared virtualenv first (do **not** run bare `uv run`, which would re-sync and strip the editable `x2studio_rl` install):

```bash
source /home/suzumiyaharuhi/Desktop/X2Studio/env.sh

# List registered X2 tasks
isaaclab list_envs --keyword X2

# Train with PPO (asymmetric policy/critic, symmetry augmentation)
isaaclab train --rl_library rsl_rl --task X2-Flat-Omni-v0 \
    --num_envs 512 --max_iterations 3000 physics=newton_mjwarp

# Train with native RSL-RL FlashSAC (same MDP2 env, same symmetry augmentation)
isaaclab train --rl_library rsl_rl --agent rsl_rl_sac_cfg_entry_point \
    --task X2-Flat-Omni-v0 --num_envs 512 --max_iterations 6600 physics=newton_mjwarp

# Play / visualize a checkpoint
isaaclab play --rl_library rsl_rl --task X2-Flat-Omni-v0 --checkpoint latest --viz newton
```

On an 8 GB VRAM GPU (e.g. RTX 4060 Laptop), start with `--num_envs 256`–`512` (FlashSAC automatically caps replay buffer memory via `max_replay_memory_fraction=0.35`).
