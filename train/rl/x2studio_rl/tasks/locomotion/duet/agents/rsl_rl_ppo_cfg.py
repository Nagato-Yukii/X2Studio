"""Asymmetric actor and critic with sagittal mirror loss for X2-Duet-v0."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)


@configclass
class DuetPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "x2studio_rl.algo.duet_ppo:DuetPPO"
    entropy_hold_updates: int = 4000
    entropy_end_update: int = 6000
    entropy_final: float = 0.004


@configclass
class X2DuetPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 500
    experiment_name = "x2_duet_ppo"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}  # noqa: RUF012 - configclass copies defaults
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = DuetPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            data_augmentation_func="x2studio_rl.mdp.duet_symmetry:compute_symmetric_states",
            mirror_loss_coeff=0.5,
        ),
    )
