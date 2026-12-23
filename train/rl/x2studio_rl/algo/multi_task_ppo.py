"""Asymmetric Multi-Task Actor-Critic + Per-Task Critics + Aux Velocity Supervision (`X2-Walk-v0`).

Architecture:
  1. **Actor** (:class:`AuxVelActorModel`):
     - Consumes the unified 390-dim ``policy`` observation group (zero task ID, zero force sensor).
     - Keeps ``obs_normalizer``, ``mlp`` (``[512, 256, 128] -> 23``), and ``distribution`` state-dict
       keys identical to standard ``MLPModel`` for optional pretrained warm-starting.
     - Adds a side linear head ``aux_vel_head: 128 -> 3`` tapped from the penultimate hidden layer
       to predict effective target velocity ``[vx_eff, vy_eff, wz_eff]``.
     - ``as_jit()`` / ``as_onnx()`` drop ``aux_vel_head`` automatically, exporting an exact
       ``[1, 390] -> [1, 23]`` inference graph.
  2. **Per-Task Independent Critics** (:class:`DualTaskCriticModel`):
     - ``critic_cmd``: ``MLPModel`` on ``obs_groups["critic"]`` (415 dims).
     - ``critic_pull``: ``MLPModel`` on ``obs_groups["critic_pull"]`` (415 + 11 = 426 dims including
       privileged hand-pull engagement, forces, and effective velocity).
     - Zero shared parameters, separate ``EmpiricalNormalization`` updated strictly on each task's
       own transitions, exact ``torch.where`` routing (zero cross-task gradient leakage), and
       independent gradient clipping per critic.
  3. **Cross-Task Joint Advantage Normalization** (:class:`MultiTaskAuxPPO`):
     - Preserves RSL-RL's native ``PPO.compute_returns()`` with ``normalize_advantage_per_mini_batch=False``
       so GAE advantages are normalized jointly across ALL environments and BOTH tasks.
     - Supervises ``aux_vel_head`` via MSE against ``obs["task_meta"][:, 1:4]`` (``cmd_vel`` on
       ``cmd_walk`` worlds, admittance ``v_eff(F_hand)`` on ``hand_pull`` worlds).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class, resolve_obs_groups, unpad_trajectories


def _resolve_checkpoint_path(path_str: str) -> Path:
    """Resolve an absolute or repo-relative checkpoint path."""
    path = Path(path_str).expanduser()
    if path.is_absolute() or path.exists():
        return path
    # Resolve relative to X2Studio repo root (4 levels up from .../train/rl/x2studio_rl/algo/multi_task_ppo.py)
    repo_root = Path(__file__).resolve().parents[4]
    candidate = repo_root / path
    if candidate.exists():
        return candidate
    return path


class AuxVelActorModel(MLPModel):
    """MLP actor with an auxiliary 3D effective-velocity head tapped off the penultimate layer.

    State-dict keys for ``obs_normalizer``, ``mlp``, and ``distribution`` are byte-for-byte
    compatible with standard :class:`rsl_rl.models.MLPModel`. Export methods :meth:`as_jit` and
    :meth:`as_onnx` inherit directly from :class:`MLPModel` and omit ``aux_vel_head``.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        network_cfg: dict | None = None,
        distribution_cfg: dict | None = None,
        aux_vel_dim: int = 3,
    ) -> None:
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            network_cfg=network_cfg,
            distribution_cfg=distribution_cfg,
        )
        if not isinstance(self.mlp, nn.Sequential) or len(self.mlp) < 2 or not isinstance(self.mlp[-1], nn.Linear):
            raise ValueError(
                "AuxVelActorModel requires a standard nn.Sequential MLP ending with nn.Linear; "
                f"got {type(self.mlp).__name__}."
            )
        penultimate_dim = int(self.mlp[-1].in_features)
        self.aux_vel_dim = int(aux_vel_dim)
        self.aux_vel_head = nn.Linear(penultimate_dim, self.aux_vel_dim)
        nn.init.orthogonal_(self.aux_vel_head.weight, gain=0.5)
        nn.init.zeros_(self.aux_vel_head.bias)
        self.last_aux_vel: torch.Tensor | None = None

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        h = latent
        # Index integer layers rather than slicing `self.mlp[:-1]`, because `rsl_rl.modules.MLP`
        # subclasses `nn.Sequential` with a custom `__init__` incompatible with `Sequential.__getitem__(slice)`.
        for idx in range(len(self.mlp) - 1):
            h = self.mlp[idx](h)
        self.last_aux_vel = self.aux_vel_head(h)
        mlp_output = self.mlp[-1](h)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output


class DualTaskCriticModel(nn.Module):
    """Two completely independent critics routed by ``obs[task_meta_group][:, 0] > 0.5``.

    - ``critic_cmd`` handles ``cmd_walk`` worlds (``task_id == 0``) using ``obs_groups[obs_set]``.
    - ``critic_pull`` handles ``hand_pull`` worlds (``task_id == 1``) using ``obs_groups[pull_obs_set]``.

    Each critic owns its own MLP parameters and ``EmpiricalNormalization`` statistics, ensuring
    zero parameter sharing and zero cross-task gradient or normalizer leakage.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        network_cfg: dict | None = None,
        distribution_cfg: dict | None = None,
        pull_obs_set: str = "critic_pull",
        task_meta_group: str = "task_meta",
    ) -> None:
        super().__init__()
        if distribution_cfg is not None:
            raise ValueError("DualTaskCriticModel does not support an output distribution.")
        if task_meta_group not in obs:
            raise ValueError(
                f"Task metadata observation group {task_meta_group!r} not found in obs keys {list(obs.keys())}."
            )
        self.obs_normalization = obs_normalization
        self.task_meta_group = task_meta_group
        self.pull_obs_set = pull_obs_set

        self.critic_cmd = MLPModel(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            network_cfg=network_cfg,
        )
        self.critic_pull = MLPModel(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=pull_obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            network_cfg=network_cfg,
        )

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        is_pull = obs[self.task_meta_group][:, 0:1] > 0.5
        v_cmd = self.critic_cmd(obs)
        v_pull = self.critic_pull(obs)
        return torch.where(is_pull, v_pull, v_cmd)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        self.critic_cmd.reset(dones, hidden_state)
        self.critic_pull.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    def update_normalization(self, obs: TensorDict) -> None:
        """Update each critic's observation normalizer strictly on its own task's rows."""
        if not self.obs_normalization:
            return
        is_pull = obs[self.task_meta_group][:, 0] > 0.5
        is_cmd = ~is_pull
        if is_cmd.any() and self.critic_cmd.obs_groups:
            cmd_obs = torch.cat([obs[g][is_cmd] for g in self.critic_cmd.obs_groups], dim=-1)
            self.critic_cmd.obs_normalizer.update(cmd_obs)  # type: ignore[attr-defined]
        if is_pull.any() and self.critic_pull.obs_groups:
            pull_obs = torch.cat([obs[g][is_pull] for g in self.critic_pull.obs_groups], dim=-1)
            self.critic_pull.obs_normalizer.update(pull_obs)  # type: ignore[attr-defined]

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Critics are not exported to TorchScript.")

    def as_onnx(self) -> nn.Module:
        raise NotImplementedError("Critics are not exported to ONNX.")


class MultiTaskAuxPPO(PPO):
    """PPO with cross-task joint advantage normalization, dual per-task critics, and aux velocity MSE."""

    def __init__(
        self,
        actor: AuxVelActorModel,
        critic: DualTaskCriticModel,
        storage: RolloutStorage,
        *args: Any,
        aux_vel_loss_coef: float = 0.5,
        aux_vel_warmup_iters: int = 100,
        max_learning_rate: float = 1.0e-3,
        task_meta_group: str = "task_meta",
        warm_start_checkpoint: str | None = None,
        warm_start_init_std: float | None = 0.55,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("normalize_advantage_per_mini_batch", False):
            raise ValueError(
                "MultiTaskAuxPPO requires normalize_advantage_per_mini_batch=False so advantages are "
                "normalized jointly across all environments and tasks."
            )
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.aux_vel_loss_coef = float(aux_vel_loss_coef)
        self.aux_vel_warmup_iters = max(int(aux_vel_warmup_iters), 0)
        self.max_learning_rate = float(max_learning_rate)
        self.task_meta_group = str(task_meta_group)
        self.warm_start_checkpoint = warm_start_checkpoint
        self.warm_start_init_std = warm_start_init_std
        self._update_step = 0
        self._warm_started = False
        self._loaded_from_checkpoint = False

    def apply_warm_start(self) -> None:
        """Load the configured pretrained checkpoint once for a fresh training run."""
        if self._warm_started or self._loaded_from_checkpoint or not self.warm_start_checkpoint:
            return
        self._load_warm_start(self.warm_start_checkpoint, self.warm_start_init_std)
        self._warm_started = True

    def train_mode(self) -> None:
        self.apply_warm_start()
        super().train_mode()

    def _load_warm_start(self, ckpt_path_str: str, init_std: float | None) -> None:
        """Warm-start actor trunk + normalizer + critic_cmd from a pretrained single-critic walk checkpoint."""
        ckpt_path = _resolve_checkpoint_path(ckpt_path_str)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"MultiTaskAuxPPO warm_start_checkpoint not found: {ckpt_path_str!r} (resolved: {ckpt_path})."
            )
        ckpt = torch.load(ckpt_path, weights_only=False, map_location=self.device)
        if "actor_state_dict" not in ckpt or "critic_state_dict" not in ckpt:
            raise KeyError(
                f"Warm-start checkpoint {ckpt_path} must contain 'actor_state_dict' and 'critic_state_dict'."
            )

        missing, unexpected = self._raw_actor.load_state_dict(ckpt["actor_state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("aux_vel_head.")]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Warm-start actor mismatch from {ckpt_path}: missing={missing}, unexpected={unexpected}"
            )

        if init_std is not None and self._raw_actor.distribution is not None:
            dist = self._raw_actor.distribution
            if hasattr(dist, "std_param"):
                with torch.no_grad():
                    dist.std_param.fill_(float(init_std))
            elif hasattr(dist, "log_std_param"):
                with torch.no_grad():
                    dist.log_std_param.fill_(math.log(float(init_std)))

        if isinstance(self._raw_critic, DualTaskCriticModel):
            self._raw_critic.critic_cmd.load_state_dict(ckpt["critic_state_dict"], strict=True)
        else:
            self._raw_critic.load_state_dict(ckpt["critic_state_dict"], strict=True)

        print(
            f"[MultiTaskAuxPPO] Warm-started actor + critic_cmd from {ckpt_path} "
            f"(reset_std={init_std}, fresh aux_vel_head & critic_pull)."
        )

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Run PPO epochs with aux effective-velocity MSE and per-task critic diagnostics."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy_loss = 0.0
        mean_aux_vel_loss = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None

        # Linearly ramp aux_vel_loss_coef over warmup iterations so the fresh aux_vel_head
        # aligns to the warm-started trunk before pushing full gradients into shared layers.
        if self.aux_vel_warmup_iters > 0:
            warmup_scale = min(1.0, float(self._update_step + 1) / float(self.aux_vel_warmup_iters))
        else:
            warmup_scale = 1.0
        effective_aux_coef = self.aux_vel_loss_coef * warmup_scale

        # Per-task weighted sums for accurate diagnostics across mini-batches
        aux_sq_cmd_sum = 0.0
        aux_sq_cmd_cnt = 0.0
        aux_sq_pull_sum = 0.0
        aux_sq_pull_cnt = 0.0
        val_cmd_sum = 0.0
        val_cmd_cnt = 0.0
        val_pull_sum = 0.0
        val_pull_cnt = 0.0
        kl_cmd_sum = 0.0
        kl_cmd_cnt = 0.0
        kl_pull_sum = 0.0
        kl_pull_cnt = 0.0

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            with torch.amp.autocast(
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                # Capture aux head output BEFORE symmetry.compute_loss overwrites actor.last_aux_vel.
                if self._raw_actor.last_aux_vel is None:
                    raise RuntimeError("AuxVelActorModel.last_aux_vel was not populated during forward pass.")
                aux_vel_pred = self._raw_actor.last_aux_vel[:original_batch_size]

                actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore[arg-type]
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                meta = batch.observations[self.task_meta_group][:original_batch_size]
                is_pull = meta[:, 0] > 0.5
                is_cmd = ~is_pull
                target_vel = meta[:, 1:4]

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore[arg-type]
                        kl_mean = torch.mean(kl)
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate
                        if is_cmd.any():
                            kl_cmd_sum += float(kl[is_cmd].sum().item())
                            kl_cmd_cnt += float(is_cmd.sum().item())
                        if is_pull.any():
                            kl_pull_sum += float(kl[is_pull].sum().item())
                            kl_pull_cnt += float(is_pull.sum().item())

                # Surrogate loss (uses jointly normalized advantages from compute_returns)
                ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))  # type: ignore[union-attr]
                surrogate = -batch.advantages.squeeze(-1) * ratio  # type: ignore[union-attr]
                surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(  # type: ignore[union-attr]
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Per-sample value loss (gradients route strictly to each sample's own critic)
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    per_sample_val_loss = torch.max(value_losses, value_losses_clipped).squeeze(-1)
                else:
                    per_sample_val_loss = (batch.returns - values).pow(2).squeeze(-1)
                value_loss = per_sample_val_loss.mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                # Auxiliary effective-velocity supervision loss (Option A: shared trunk + side 3D head)
                per_sample_aux_mse = F.mse_loss(aux_vel_pred, target_vel, reduction="none").mean(dim=-1)
                aux_vel_loss = per_sample_aux_mse.mean()

                loss = (
                    surrogate_loss
                    + self.value_loss_coef * value_loss
                    + self.entropy_coef * entropy_loss
                    + effective_aux_coef * aux_vel_loss
                )

                rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None  # type: ignore[union-attr]

                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # Backprop and independent gradient clipping
            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            if isinstance(self._raw_critic, DualTaskCriticModel):
                # Clip each task critic independently so large early critic_pull grads never dampen critic_cmd.
                nn.utils.clip_grad_norm_(self._raw_critic.critic_cmd.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self._raw_critic.critic_pull.parameters(), self.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            # Accumulate scalar diagnostics
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy_loss += entropy_loss.item()
            mean_aux_vel_loss += aux_vel_loss.item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

            with torch.no_grad():
                orig_val_loss = per_sample_val_loss[:original_batch_size]
                n_cmd = float(is_cmd.sum().item())
                n_pull = float(is_pull.sum().item())
                if n_cmd > 0.0:
                    aux_sq_cmd_sum += float(per_sample_aux_mse[is_cmd].sum().item())
                    aux_sq_cmd_cnt += n_cmd
                    val_cmd_sum += float(orig_val_loss[is_cmd].sum().item())
                    val_cmd_cnt += n_cmd
                if n_pull > 0.0:
                    aux_sq_pull_sum += float(per_sample_aux_mse[is_pull].sum().item())
                    aux_sq_pull_cnt += n_pull
                    val_pull_sum += float(orig_val_loss[is_pull].sum().item())
                    val_pull_cnt += n_pull

        # Update observation normalizers (DualTaskCriticModel isolates cmd vs pull stats internally)
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)  # type: ignore[arg-type]
        self.critic.update_normalization(obs)  # type: ignore[arg-type]
        if self.rnd:
            self.rnd.update_normalization(obs)  # type: ignore[arg-type]

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy_loss /= num_updates
        mean_aux_vel_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        loss_dict: dict[str, float] = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy_loss,
            "aux_vel": mean_aux_vel_loss,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss  # type: ignore[assignment]
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss  # type: ignore[assignment]

        stats_dict: dict[str, float] = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
            "AuxVel/coef": effective_aux_coef,
            "AuxVel/mse_cmd": aux_sq_cmd_sum / max(aux_sq_cmd_cnt, 1.0),
            "AuxVel/mse_pull": aux_sq_pull_sum / max(aux_sq_pull_cnt, 1.0),
            "Critic/value_loss_cmd": val_cmd_sum / max(val_cmd_cnt, 1.0),
            "Critic/value_loss_pull": val_pull_sum / max(val_pull_cnt, 1.0),
            "KL/cmd": kl_cmd_sum / max(kl_cmd_cnt, 1.0),
            "KL/pull": kl_pull_sum / max(kl_pull_cnt, 1.0),
        }
        if self.rnd:
            stats_dict["Rnd/rnd_weight"] = self.rnd.weight

        self._update_step += 1
        self.storage.clear()
        return loss_dict, stats_dict

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["aux_update_step"] = self._update_step
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iter = super().load(loaded_dict, load_cfg, strict)
        self._update_step = int(loaded_dict.get("aux_update_step", loaded_dict.get("iter", 0)))
        self._loaded_from_checkpoint = True
        return load_iter

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MultiTaskAuxPPO:
        """Construct MultiTaskAuxPPO resolving ``actor``, ``critic``, ``critic_pull``, and ``task_meta`` sets."""
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])

        # Decouple pretrained warm-start from resuming an existing multi-task checkpoint.
        if cfg.get("resume", False):
            alg_cfg["warm_start_checkpoint"] = None

        default_sets = ["actor", "critic", "critic_pull", "task_meta"]
        if "rnd_cfg" in alg_cfg and alg_cfg["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets, fallback_to_policy=False)

        alg_cfg = resolve_rnd_config(alg_cfg, obs, cfg["obs_groups"], env)
        alg_cfg = resolve_symmetry_config(alg_cfg, env)

        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg).to(device)
        print(f"Actor Model: {actor}")
        if alg_cfg.pop("share_cnn_encoders", None):
            critic_cfg["cnns"] = actor.cnns
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")

        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        alg: MultiTaskAuxPPO = alg_class(actor, critic, storage, device=device, **alg_cfg, multi_gpu_cfg=cfg["multi_gpu"])
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
