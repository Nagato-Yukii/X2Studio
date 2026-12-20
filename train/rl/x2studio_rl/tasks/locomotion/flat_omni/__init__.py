"""MDP2 flat omnidirectional velocity-tracking task registration for X2 Ultra."""

import gymnasium as gym

from . import agents

gym.register(
    id="X2-Flat-Omni-v0",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:X2FlatOmniEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:X2FlatOmniPPORunnerCfg",
        "rsl_rl_sac_cfg_entry_point": f"{agents.__name__}.rsl_rl_sac_cfg:X2FlatOmniSACRunnerCfg",
        "default_agent": "rsl_rl",
    },
)
