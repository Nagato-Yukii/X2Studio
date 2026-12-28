"""Register the X2 Ultra DreamWaQ task."""

import gymnasium as gym

from .env_cfg import X2DreamWaQEnvCfg

gym.register(
    id="X2-DreamWaQ-v0",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": X2DreamWaQEnvCfg,
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:X2DreamWaQPPORunnerCfg",
    },
)
