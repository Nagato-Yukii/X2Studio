"""Gym registration for AgiBot X2 Ultra omnidirectional + hand-guided walking (`X2-Walk-v0`)."""

import gymnasium as gym

from . import agents
from .env_cfg import X2WalkEnvCfg

gym.register(
    id="X2-Walk-v0",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": X2WalkEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:X2WalkPPORunnerCfg",
    },
)

__all__ = ["X2WalkEnvCfg"]
