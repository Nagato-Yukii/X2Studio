"""Shared RSL-RL PPO runner config for `X2-Flat-Omni-v0` (MDP2)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

X2_PPO_SYMMETRY_CFG = RslRlSymmetryCfg(
    # Disable PPO data augmentation to avoid RSL-RL's old_actions_log_prob.repeat() ratio bias;
    # use mirror loss instead for unbiased on-policy sagittal symmetry regularization.
    use_data_augmentation=False,
    use_mirror_loss=True,
    data_augmentation_func="x2studio_rl.mdp.symmetry:compute_symmetric_states",
    mirror_loss_coeff=0.2,
)

X2_SAC_SYMMETRY_CFG = RslRlSymmetryCfg(
    # Off-policy FlashSAC replays transitions symmetrically without PPO importance-ratio bias.
    use_data_augmentation=True,
    use_mirror_loss=False,
    data_augmentation_func="x2studio_rl.mdp.symmetry:compute_symmetric_states",
    mirror_loss_coeff=0.0,
)


@configclass
class X2FlatOmniPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "x2_flat_omni_ppo"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=X2_PPO_SYMMETRY_CFG,
    )
