"""RSL-RL Asymmetric Multi-Task PPO runner config for `X2-Walk-v0`."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)


@configclass
class AuxVelActorModelCfg(RslRlMLPModelCfg):
    """Actor config resolving :class:`x2studio_rl.algo.multi_task_ppo.AuxVelActorModel`."""

    class_name: str = "x2studio_rl.algo.multi_task_ppo:AuxVelActorModel"
    aux_vel_dim: int = 3


@configclass
class DualTaskCriticModelCfg(RslRlMLPModelCfg):
    """Per-task dual critic config resolving :class:`x2studio_rl.algo.multi_task_ppo.DualTaskCriticModel`."""

    class_name: str = "x2studio_rl.algo.multi_task_ppo:DualTaskCriticModel"
    pull_obs_set: str = "critic_pull"
    task_meta_group: str = "task_meta"


@configclass
class MultiTaskAuxPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO algorithm config resolving :class:`x2studio_rl.algo.multi_task_ppo.MultiTaskAuxPPO`."""

    class_name: str = "x2studio_rl.algo.multi_task_ppo:MultiTaskAuxPPO"
    aux_vel_loss_coef: float = 0.5
    aux_vel_warmup_iters: int = 100
    max_learning_rate: float = 1.0e-3
    task_meta_group: str = "task_meta"
    # Optional path to a pretrained single-critic walk checkpoint for warm-starting actor + critic_cmd.
    warm_start_checkpoint: str | None = None
    warm_start_init_std: float | None = 0.55


X2_WALK_SYMMETRY_CFG = RslRlSymmetryCfg(
    # Mirror loss provides unbiased on-policy sagittal symmetry without PPO importance-ratio bias.
    use_data_augmentation=False,
    use_mirror_loss=True,
    data_augmentation_func="x2studio_rl.mdp.symmetry:compute_symmetric_states",
    mirror_loss_coeff=0.2,
)


@configclass
class X2WalkPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 100
    experiment_name = "x2_walk_ppo"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["critic"],
        "critic_pull": ["critic", "hand_pull_priv"],
        "task_meta": ["task_meta"],
    }
    actor: AuxVelActorModelCfg = AuxVelActorModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.55),
        aux_vel_dim=3,
    )
    critic: DualTaskCriticModelCfg = DualTaskCriticModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        pull_obs_set="critic_pull",
        task_meta_group="task_meta",
    )
    algorithm: MultiTaskAuxPpoAlgorithmCfg = MultiTaskAuxPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        aux_vel_loss_coef=0.5,
        aux_vel_warmup_iters=100,
        max_learning_rate=1.0e-3,
        task_meta_group="task_meta",
        warm_start_checkpoint=None,
        warm_start_init_std=0.55,
        symmetry_cfg=X2_WALK_SYMMETRY_CFG,
    )
