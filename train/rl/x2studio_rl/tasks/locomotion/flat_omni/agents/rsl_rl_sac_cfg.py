"""Native RSL-RL FlashSAC runner config for `X2-Flat-Omni-v0` (MDP2)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlQMLPModelCfg,
    RslRlResidualMLPCfg,
    RslRlResidualMLPModelCfg,
    RslRlSacAlgorithmCfg,
    RslRlSacRunnerCfg,
)

from .rsl_rl_ppo_cfg import X2_SAC_SYMMETRY_CFG


@configclass
class X2FlatOmniSACRunnerCfg(RslRlSacRunnerCfg):
    """FlashSAC runner configuration for X2 Ultra flat omnidirectional walking."""

    num_steps_per_env = 8
    max_iterations = 6600
    save_interval = 500
    experiment_name = "x2_flat_omni_sac"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlResidualMLPModelCfg(
        hidden_dims=[],
        activation="relu",
        network_cfg=RslRlResidualMLPCfg(hidden_dim=128, num_blocks=2),
        distribution_cfg=RslRlMLPModelCfg.SquashedGaussianDistributionCfg(action_range=(-3.0, 3.0)),
    )
    critic = RslRlQMLPModelCfg(
        hidden_dims=[],
        activation="relu",
        network_cfg=RslRlResidualMLPCfg(hidden_dim=256, num_blocks=2),
    )
    algorithm = RslRlSacAlgorithmCfg(
        gamma=0.99,
        num_updates=64,
        actor_learning_rate=3.0e-4,
        critic_learning_rate=3.0e-4,
        alpha_learning_rate=3.0e-4,
        learning_rate_schedule="cosine",
        final_learning_rate_ratio=0.5,
        num_schedule_updates=None,
        num_warmup_transitions=8192,
        max_replay_memory_fraction=0.35,
        use_cuda_graph=True,
        symmetry_cfg=X2_SAC_SYMMETRY_CFG,
    )
